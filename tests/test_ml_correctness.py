import importlib.util
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.distance import cityblock
from hdbscan.validity import validity_index

ROOT = Path(__file__).resolve().parents[1]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_dbcv_matches_reference_and_noise():
    helper = load('dbscan_helper', 'Clustering DBSCAN/dbscan_lab_helper.py')
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.normal(0, .1, (10, 2)), rng.normal(3, .1, (10, 2)), [[9., 9.]]])
    labels = np.array([4] * 10 + [8] * 10 + [-1])
    normalized = np.array([0] * 10 + [1] * 10 + [-1])
    assert helper.DBCV(x, labels) == pytest.approx(validity_index(x, normalized))
    assert helper.DBCV(x, labels, cityblock) == pytest.approx(validity_index(x, normalized, metric='cityblock'))
    assert helper.DBCV(x, labels) > 0.8

def test_dbcv_rejects_single_cluster():
    helper = load('dbscan_helper', 'Clustering DBSCAN/dbscan_lab_helper.py')
    with pytest.raises(ValueError):
        helper.DBCV(np.array([[0., 0.], [1., 1.]]), np.array([0, 0]))

def test_confusion_helper_handles_one_class(capsys):
    helper = load('confusion_helper', 'Logistic Regression/helper_confusion_matrix.py')
    helper.conf_matrix([0, 0], [0.1, 0.2])
    assert 'nan' not in capsys.readouterr().out.lower()

def test_rule_graph_small_and_empty_inputs(monkeypatch):
    import pandas as pd
    import matplotlib.pyplot as plt
    helper = load('rules_helper', 'Association Rules/apriori_helper.py')
    monkeypatch.setattr(plt, 'show', lambda: None)
    rules = pd.DataFrame([{'antecedents': frozenset(['a']), 'consequents': frozenset(['b']), 'lift': 2.}])
    helper.draw_graph(rules, 23, metric='lift')
    helper.draw_graph(rules.head(0), 23)
    plt.close('all')
