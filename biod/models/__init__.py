from .gbench import gbenchCNN


def model_getter(model_name: str = ''):
    if model_name == 'gbench_cnn':
        return gbenchCNN
    else:
        raise ValueError()