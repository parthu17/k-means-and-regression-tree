import numpy as np 
from kmeans import (init_centroids,assign_clusters,update_centroids,inertia,KMeans)

def test_assign_clusters():
    X=np.array([[1,2],[3,4],[5,6]])
    C=np.array([[0,0],[4,4]])
    assert list(assign_clusters(X,C)) == [0,1,1]

def test_update_centroids():
    X=np.array([[0,0],[2,2],[10,10]])
    labels=np.array([0,0,1])
    C=update_centroids(X,labels,2,np.zeros((2,2)))
    assert np.allclose(C,[[1.,1.],[10.,10.]])

def test_update_keeps_old_centroid_when_cluster_empty():
    X=np.array([[0,0],[2,2]])
    labels=np.array([0,0])
    old=np.array([[9,9],[7,7]])
    C=update_centroids(X,labels,2,old)
    assert np.allclose(C[1],[7.,7.])

def test_inertia():
    X=np.array([[0,0],[2,0]])
    assert np.isclose(inertia(X,np.array([0,0]),np.array([[1,0]])),2.0)

def test_init_centroids_are_distinct_data_points():
    X=np.arange(20).reshape(10,2)
    C=init_centroids(X,3,np.random.default_rng(0))
    assert C.shape == (3,2)
    assert len({tuple(r) for r in C})==3
