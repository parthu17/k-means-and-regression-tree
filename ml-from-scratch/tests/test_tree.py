import numpy as np
from regressiontree import (variance,split_dataset,best_split,DecisionTreeRegressor)

def test_variance():
    assert np.isclose(variance(np.array([5,5,5])),0.0)
    assert np.isclose(variance(np.array([2,4,10,12])),17.0)

def test_best_split_one_feature():
    X=np.array([[1],[2],[3],[10],[11],[12]])
    y=np.array([5,6,7,20,21,22])
    feature,threshold,gain=best_split(X,y)
    assert feature==0
    assert np.isclose(threshold,6.5)
    assert np.isclose(gain,56.25)

def test_split_dataset():
    X=np.array([[1],[2],[10],[11]])
    y=np.array([5,6,20,21])
    Xl,yl,Xr,yr=split_dataset(X,y,0,6.0)
    assert list(yl)==[5.,6.]
    assert list(yr)==[20.,21.]

def test_best_split_returns_none_for_pure_node():
    X=np.array([[1.],[2.]])
    y=np.array([7.,7.])
    assert best_split(X,y) is None

def test_tree_learns_simple_split():
    X=np.array([[1.],[2.],[3.],[10.],[11.],[12.]])
    y=np.array([5.,6.,7.,20.,21.,22.])
    t=DecisionTreeRegressor(max_depth=1).fit(X,y)
    assert np.allclose(t.predict(X),[6,6,6,21,21,21])
    assert np.allclose(t.predict(np.array([[4.],[9.]])),[6.,21.])

def test_max_depth_zero_gives_mean():
    X=np.array([[1],[2],[3],[10],[11],[12]])
    y=np.array([5,6,7,20,21,22])
    t=DecisionTreeRegressor(max_depth=0).fit(X,y)
    assert np.allclose(t.predict(X),float(y.mean()))
