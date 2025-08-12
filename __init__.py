from .mindspore_tab_model import MindSporeTabNetClassifier, MindSporeTabNetRegressor
from .mindspore_pretrainer import MindSporeTabNetPretrainer

# 为了让您的主脚本可以“原封不动”地调用，我们在这里进行别名设置
TabNetClassifier = MindSporeTabNetClassifier
TabNetRegressor = MindSporeTabNetRegressor
TabNetPretrainer = MindSporeTabNetPretrainer

__all__ = [
    'TabNetClassifier',
    'TabNetRegressor',
    'TabNetPretrainer',
]