from methods.spar import Learner


def get_model(model_name, args):
    name = model_name.lower()
    options = {
            'spar': Learner,
               }
    return options[name](args)

