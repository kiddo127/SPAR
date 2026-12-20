import logging
import copy
import numpy as np
import torch
from torch import nn
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from models.base import BaseLearner
from utils.inc_net import SPARNet
from torch.distributions.multivariate_normal import MultivariateNormal
from tqdm import tqdm
from utils.rank_scheduler import effective_rank, update_score

num_workers = 16


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = SPARNet(args, pretrained=True)
        self.batch_size = args['batch_size']
        self.epochs = args['epochs']
        self.lrate = args['lrate']
        self.lrate_decay = args['lrate_decay']
        self.weight_decay = args['weight_decay']
        self.milestones = args['milestones']
        if 'bcb_lrscale' in args.keys():
            self.bcb_lrscale = args['bcb_lrscale']
        else:
            self.bcb_lrscale = 1.0 / 100
        if self.bcb_lrscale == 0:
            self.fix_bcb = True
        else:
            self.fix_bcb = False

        self.ca_epochs = args['ca_epochs']
        self.use_ca = args.get('use_ca', True)

        self.args = args
        self.seed = args['seed']
        self.task_sizes = []

        self.use_distill = args.get('use_distill', False)
        self.distill_weight = args.get('distill_weight', 0.25)

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        self._cur_task += 1

        task_size = data_manager.get_task_size(self._cur_task)
        self.task_sizes.append(task_size)
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self.topk = self._total_classes if self._total_classes < 5 else 5
        self._network.update_fc(data_manager.get_task_size(self._cur_task))
        logging.info('Learning on {}-{}'.format(self._known_classes, self._total_classes))

        self._network.to(self._device)

        train_dset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),
                                              source='train', mode='train',
                                              appendent=[])
        test_dset = data_manager.get_dataset(np.arange(0, self._total_classes), source='test', mode='test')

        self.train_loader = DataLoader(train_dset, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)
        self.test_loader = DataLoader(test_dset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)

        self._stage1_training(self.train_loader, self.test_loader)

        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

        self._merge_lora()
        if self.use_ca:
            self._compute_class_mean(data_manager)
            if self._cur_task > 0 and self.ca_epochs > 0:
                self._stage2_compact_classifier(task_size)

    def explore_task(self, data_manager):
        """Probe the new task with one epoch of direct fine-tuning (no LoRA) to measure
        the spectral demand of each adapted layer, then restore the pre-probe weights."""
        task_idx = self._cur_task + 1
        task_size = data_manager.get_task_size(task_idx)

        backbone_state = {
            k: v.detach().clone().cpu()
            for k, v in self._network.backbone.state_dict().items()
        }
        fc_snapshot = copy.deepcopy(self._network.fc)

        self._total_classes = self._known_classes + task_size
        self.topk = self._total_classes if self._total_classes < 5 else 5
        self._network.update_fc(task_size)
        self._network.to(self._device)

        train_dset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source='train', mode='train', appendent=[])
        self.train_loader = DataLoader(train_dset, batch_size=self.batch_size,
                                       shuffle=True, num_workers=num_workers)

        for p in self._network.parameters():
            p.requires_grad = True

        self._run_explore_epoch()

        mlp_ranks, attn_ranks = [], []
        for i, block in enumerate(self._network.backbone.blocks):
            delta = (block.mlp.fc1.weight.detach()
                     - backbone_state['blocks.{}.mlp.fc1.weight'.format(i)].to(self._device))
            r_mlp = effective_rank(delta)
            block.mlp.scores.append(update_score(r_mlp, delta))
            delta = (block.attn.qkv.weight.detach()
                     - backbone_state['blocks.{}.attn.qkv.weight'.format(i)].to(self._device))
            r_attn = effective_rank(delta)
            block.attn.scores.append(update_score(r_attn, delta))
            mlp_ranks.append(r_mlp)
            attn_ranks.append(r_attn)

        self._network.backbone.load_state_dict(backbone_state)
        self._network.fc = fc_snapshot

        logging.info('Task {} effective ranks (MLP, mean {:.2f}): {}'.format(
            task_idx, sum(mlp_ranks) / len(mlp_ranks),
            ['{:.1f}'.format(r) for r in mlp_ranks]))
        logging.info('Task {} effective ranks (Attn, mean {:.2f}): {}'.format(
            task_idx, sum(attn_ranks) / len(attn_ranks),
            ['{:.1f}'.format(r) for r in attn_ranks]))

    def _run_explore_epoch(self):
        optimizer = optim.SGD(self._network.parameters(), lr=self.lrate,
                              momentum=0.9, weight_decay=self.weight_decay)
        self._network.train()
        losses = 0.
        for _, inputs, targets in self.train_loader:
            inputs, targets = inputs.to(self._device), targets.to(self._device)
            logits = self._network(inputs)['logits']
            cur_targets = torch.where(targets - self._known_classes >= 0,
                                      targets - self._known_classes, -100)
            loss = F.cross_entropy(logits[:, self._known_classes:], cur_targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses += loss.item()
        logging.info('Explore task {} loss {:.3f}'.format(
            self._cur_task + 1, losses / len(self.train_loader)))

    def _run(self, train_loader, test_loader, optimizer, scheduler):
        prog_bar = tqdm(range(self.epochs))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                if self._cur_task > 0 and self.use_distill:
                    for block in self._network.backbone.blocks:
                        block.mlp.role = 'teacher'
                        block.attn.role = 'teacher'
                    with torch.no_grad():
                        tea_logits = self._network(inputs, bcb_no_grad=self.fix_bcb)['logits']
                    for block in self._network.backbone.blocks:
                        block.mlp.role = 'student'
                        block.attn.role = 'student'
                out = self._network(inputs, bcb_no_grad=self.fix_bcb)
                logits = out['logits']
                cur_targets = torch.where(targets - self._known_classes >= 0, targets - self._known_classes, -100)
                loss = F.cross_entropy(logits[:, self._known_classes:], cur_targets)

                if self._cur_task > 0 and self.use_distill:
                    T = 2.0
                    stu_logits_old = logits[:, :self._known_classes] / T
                    tea_logits_old = tea_logits[:, :self._known_classes] / T
                    distill_loss = F.kl_div(
                        F.log_softmax(stu_logits_old, dim=1),
                        F.softmax(tea_logits_old, dim=1),
                        reduction='batchmean'
                    ) * (T * T)
                    loss += self.distill_weight * distill_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

            scheduler.step()

            train_acc = self._compute_accuracy(self._network, train_loader)
            if (epoch + 1) % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task, epoch + 1, self.epochs,
                    losses / len(train_loader), train_acc, test_acc)
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task, epoch + 1, self.epochs,
                    losses / len(train_loader), train_acc)
            prog_bar.set_description(info)
        logging.info(info)

    def _stage1_training(self, train_loader, test_loader):
        base_params = self._network.backbone.parameters()
        base_fc_params = [p for p in self._network.fc.parameters() if p.requires_grad == True]
        head_scale = 1.
        if not self.fix_bcb:
            base_params = {'params': base_params, 'lr': self.lrate * self.bcb_lrscale, 'weight_decay': self.weight_decay}
            base_fc_params = {'params': base_fc_params, 'lr': self.lrate * head_scale, 'weight_decay': self.weight_decay}
            network_params = [base_params, base_fc_params]
        else:
            for p in base_params:
                p.requires_grad = False
            network_params = [{'params': base_fc_params, 'lr': self.lrate * head_scale, 'weight_decay': self.weight_decay}]
        optimizer = optim.SGD(network_params, lr=self.lrate, momentum=0.9, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=self.milestones, gamma=self.lrate_decay)

        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        self._run(train_loader, test_loader, optimizer, scheduler)

    def _merge_lora(self):
        for block in self._network.backbone.blocks:
            block.mlp.merge_lora()
            block.attn.merge_lora()

    def _stage2_compact_classifier(self, task_size):
        for p in self._network.fc.parameters():
            p.requires_grad = True

        run_epochs = self.ca_epochs
        crct_num = self._total_classes
        param_list = [p for p in self._network.fc.parameters() if p.requires_grad]
        network_params = [{'params': param_list, 'lr': self.lrate,
                           'weight_decay': self.weight_decay}]
        optimizer = optim.SGD(network_params, lr=self.lrate, momentum=0.9, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=run_epochs)

        self._network.to(self._device)
        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        self._network.eval()
        for epoch in range(run_epochs):
            losses = 0.

            sampled_data = []
            sampled_label = []
            num_sampled_pcls = self.args.get('num_sampled_pcls', 256)

            for c_id in range(crct_num):
                t_id = c_id // task_size
                decay = (t_id + 1) / (self._cur_task + 1) * 0.1
                cls_mean = torch.tensor(self._class_means_spar[c_id], dtype=torch.float64).to(self._device) * (0.9 + decay)
                cls_cov = self._class_covs_spar[c_id].to(self._device)

                m = MultivariateNormal(cls_mean.float(), cls_cov.float())

                sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))
                sampled_data.append(sampled_data_single)
                sampled_label.extend([c_id] * num_sampled_pcls)

            sampled_data = torch.cat(sampled_data, dim=0).float().to(self._device)
            sampled_label = torch.tensor(sampled_label).long().to(self._device)

            inputs = sampled_data
            targets = sampled_label

            sf_indexes = torch.randperm(inputs.size(0))
            inputs = inputs[sf_indexes]
            targets = targets[sf_indexes]

            for _iter in range(crct_num):
                inp = inputs[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                tgt = targets[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                outputs = self._network(inp, bcb_no_grad=True, fc_only=True)
                logits = outputs['logits']

                loss = F.cross_entropy(logits[:, :crct_num], tgt)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

            scheduler.step()
            test_acc = self._compute_accuracy(self._network, self.test_loader)
            info = 'CA Task {} => Loss {:.3f}, Test_accy {:.3f}'.format(
                self._cur_task, losses / self._total_classes, test_acc)
            logging.info(info)

    def _compute_class_mean(self, data_manager):
        if hasattr(self, '_class_means_spar') and self._class_means_spar is not None:
            ori_classes = self._class_means_spar.shape[0]
            assert ori_classes == self._known_classes
            new_class_means = np.zeros((self._total_classes, self.feature_dim))
            new_class_means[:self._known_classes] = self._class_means_spar
            self._class_means_spar = new_class_means
            new_class_cov = torch.zeros((self._total_classes, self.feature_dim, self.feature_dim))
            new_class_cov[:self._known_classes] = self._class_covs_spar
            self._class_covs_spar = new_class_cov
        else:
            self._class_means_spar = np.zeros((self._total_classes, self.feature_dim))
            self._class_covs_spar = torch.zeros((self._total_classes, self.feature_dim, self.feature_dim))

        for class_idx in range(self._known_classes, self._total_classes):
            data, targets, idx_dataset = data_manager.get_dataset(np.arange(class_idx, class_idx + 1), source='train',
                                                                  mode='test', ret_data=True)
            idx_loader = DataLoader(idx_dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)
            vectors, _ = self._extract_vectors(idx_loader)

            class_mean = np.mean(vectors, axis=0)
            class_cov = torch.cov(torch.tensor(vectors, dtype=torch.float64).T) + torch.eye(class_mean.shape[-1]) * 2e-4
            self._class_means_spar[class_idx, :] = class_mean
            self._class_covs_spar[class_idx, ...] = class_cov
