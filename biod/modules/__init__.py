from .modules import BaselineModule

def module_getter(module_name: str = ''):
    if module_name == 'baseline':
        return BaselineModule
    else:
        raise ValueError()