from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVC

from . import config


def build_rf(**overrides) -> RandomForestClassifier:
    params = {**config.RF_PARAMS, **overrides}
    return RandomForestClassifier(**params)


def build_gradient_boosting(**overrides) -> GradientBoostingClassifier:
    params = {**config.GB_PARAMS, **overrides}
    return GradientBoostingClassifier(**params)


def build_svc(**overrides) -> SVC:
    params = {**config.SVC_PARAMS, **overrides}
    return SVC(**params)


def build_kmeans(**overrides) -> KMeans:
    params = {**config.KMEANS_PARAMS, **overrides}
    return KMeans(**params)


def build_gmm(**overrides) -> GaussianMixture:
    params = {**config.GMM_PARAMS, **overrides}
    return GaussianMixture(**params)


def supervised_models() -> dict:
    return {
        'Random Forest': build_rf(),
        'Gradient Boosting': build_gradient_boosting(),
        'SVM (RBF)': build_svc(),
    }


def unsupervised_models() -> dict:
    return {
        'KMeans': build_kmeans(),
        'Gaussian Mixture': build_gmm(),
    }