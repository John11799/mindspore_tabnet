# mindspore_augmentations.py

import mindspore as ms
import mindspore.ops as ops
import numpy as np


# Note: The original 'define_device' utility is no longer needed within these classes,
# as MindSpore uses a global context set by the main TabModel class.

class MindSporeRegressionSMOTE:
    """
    MindSpore implementation of SMOTE for Regression tasks.

    This will average a percentage 'p' of the elements in the batch with other elements.
    The target will be averaged as well, following a beta distribution.
    """

    def __init__(self, p=0.8, alpha=0.5, beta=0.5, seed=0):
        """
        Parameters
        ----------
        p : float, optional (default=0.8)
            Percentage of samples to apply augmentation to.
        alpha : float, optional (default=0.5)
            Alpha parameter for the beta distribution.
        beta : float, optional (default=0.5)
            Beta parameter for the beta distribution.
        seed : int, optional (default=0)
            Random seed for reproducibility.
        """
        self.seed = seed
        self._set_seed()
        self.alpha = alpha
        self.beta = beta
        self.p = p
        if (p < 0.) or (p > 1.0):
            raise ValueError("Value of p should be between 0. and 1.")

    def _set_seed(self):
        """Sets the random seed for MindSpore and NumPy."""
        ms.set_seed(self.seed)
        np.random.seed(self.seed)

    def __call__(self, X: ms.Tensor, y: ms.Tensor) -> (ms.Tensor, ms.Tensor):
        """
        Applies the augmentation to a batch of features and labels.

        Parameters
        ----------
        X : mindspore.Tensor
            Input features.
        y : mindspore.Tensor
            Input labels.

        Returns
        -------
        tuple(mindspore.Tensor, mindspore.Tensor)
            Augmented features and labels.
        """
        batch_size = X.shape[0]
        # Generate random values to select which samples to augment
        random_values = ops.rand(batch_size)
        idx_to_change = random_values < self.p

        # Generate mixing coefficients from a beta distribution
        # Ensure that the mixing coefficient for the original sample is > 0.5
        np_betas = np.random.beta(self.alpha, self.beta, batch_size) / 2 + 0.5
        random_betas = ms.Tensor(np_betas, dtype=ms.float32)

        # Generate a random permutation of indices to select mixing partners
        index_permute = ops.randperm(batch_size)

        # Apply augmentation to features (X)
        # Note: MindSpore Tensors support indexed assignment (__setitem__) in PyNative mode
        X_to_change = X[idx_to_change]
        X_permuted_to_change = X[index_permute][idx_to_change]

        X_new = random_betas[idx_to_change, None] * X_to_change + \
                (1 - random_betas[idx_to_change, None]) * X_permuted_to_change.reshape(X_to_change.shape)
        X[idx_to_change] = X_new

        # Apply augmentation to labels (y)
        y_to_change = y[idx_to_change]
        y_permuted_to_change = y[index_permute][idx_to_change]

        y_new = random_betas[idx_to_change, None] * y_to_change + \
                (1 - random_betas[idx_to_change, None]) * y_permuted_to_change.reshape(y_to_change.shape)
        y[idx_to_change] = y_new

        return X, y


class MindSporeClassificationSMOTE:
    """
    MindSpore implementation of SMOTE for Classification tasks.

    This will average a percentage 'p' of the elements in the batch with other elements.
    The target will stay unchanged and keep the value of the original row.
    """

    def __init__(self, p=0.8, alpha=0.5, beta=0.5, seed=0):
        """
        Parameters
        ----------
        p : float, optional (default=0.8)
            Percentage of samples to apply augmentation to.
        alpha : float, optional (default=0.5)
            Alpha parameter for the beta distribution.
        beta : float, optional (default=0.5)
            Beta parameter for the beta distribution.
        seed : int, optional (default=0)
            Random seed for reproducibility.
        """
        self.seed = seed
        self._set_seed()
        self.alpha = alpha
        self.beta = beta
        self.p = p
        if (p < 0.) or (p > 1.0):
            raise ValueError("Value of p should be between 0. and 1.")

    def _set_seed(self):
        """Sets the random seed for MindSpore and NumPy."""
        ms.set_seed(self.seed)
        np.random.seed(self.seed)

    def __call__(self, X: ms.Tensor, y: ms.Tensor) -> (ms.Tensor, ms.Tensor):
        """
        Applies the augmentation to a batch of features.

        Parameters
        ----------
        X : mindspore.Tensor
            Input features.
        y : mindspore.Tensor
            Input labels (returned unchanged).

        Returns
        -------
        tuple(mindspore.Tensor, mindspore.Tensor)
            Augmented features and original labels.
        """
        batch_size = X.shape[0]
        random_values = ops.rand(batch_size)
        idx_to_change = random_values < self.p

        # Generate mixing coefficients
        np_betas = np.random.beta(self.alpha, self.beta, batch_size) / 2 + 0.5
        random_betas = ms.Tensor(np_betas, dtype=ms.float32)

        # Generate permutation of indices
        index_permute = ops.randperm(batch_size)

        # Apply augmentation to features (X)
        X_to_change = X[idx_to_change]
        X_permuted_to_change = X[index_permute][idx_to_change]

        X_new = random_betas[idx_to_change, None] * X_to_change + \
                (1 - random_betas[idx_to_change, None]) * X_permuted_to_change.reshape(X_to_change.shape)
        X[idx_to_change] = X_new

        # Labels (y) are not modified in the classification case
        return X, y