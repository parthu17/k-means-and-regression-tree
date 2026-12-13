import numpy as np

#choose k centroids
def init_centroids(X,k,rng):
    n=X.shape[0]
    idx=rng.choice(n,size=k,replace=False)
    return X[idx].astype(float,copy=True)

#assignment
def assign_clusters(X,centroids):
    diff=X[:,None,:]-centroids[None,:,:]
    dist=np.sum((diff**2),axis=2)
    return np.argmin(dist,axis=1)

#update centroids
def update_centroids(X,labels,k,old):
    new_centroids=np.empty((k,X.shape[1]),dtype=float)
    for c in range(k):
        mask=labels ==c
        if(np.any(mask)):
            new_centroids[c]=X[mask].mean(axis=0)
        else:
            new_centroids[c]=old[c]
    return new_centroids

#calculate inertia
def inertia(X,labels,centroids):
    assigned=centroids[labels]
    return float(np.sum((X-assigned)**2))

class KMeans:
    def __init__(self,n_clusters=3,n_init=10,max_iter=300,tol=1e-4,random_state=None):
        if n_clusters <1 :
            raise ValueError("n clusters must be atleast 1")
        if n_init<1:
            raise ValueError("n_init must be atleast 1")
        if max_iter <1:
            raise ValueError("max_iter must be atleast 1")
        if tol <0:
            raise ValueError("tol must be non-negative")
        self.n_clusters = n_clusters
        self.n_init=n_init
        self.max_iter=max_iter
        self.tol=tol
        self.random_state=random_state
    def fit(self,X):
            X=np.asarray(X,dtype=float)
            if X.ndim !=2:
                raise ValueError(f"Explected 2D array for X but got {X.ndim}D")
            rng=np.random.default_rng(self.random_state)
            best_inertia=np.inf
            best_centroids=None
            best_labels=None
            best_n_iter=0
            best_history=[]

            for _ in range(self.n_init):
                centroids=init_centroids(X,self.n_clusters,rng)
                history=[]
                n_iter=0
                for iteration in range(1,self.max_iter+1):
                    n_iter=iteration
                    labels=assign_clusters(X,centroids)
                    new_centroids=update_centroids(X,labels,self.n_clusters,centroids)
                    current_inertia=inertia(X,labels,new_centroids)
                    history.append(current_inertia)
                    converged=np.allclose(new_centroids,centroids,rtol=0.0,atol=self.tol)
                    centroids=new_centroids
                    if converged:
                        break
                    if current_inertia <best_inertia:
                        best_inertia=current_inertia
                        best_centroids=centroids
                        best_labels=labels
                        best_n_iter=n_iter
                        best_history=history
            self.centroids=best_centroids
            self.labels=best_labels
            self.inertia=best_inertia
            self.n_iter_=best_n_iter
            self.inertia_history_=best_history
            return self
    def predict(self,X):
        if not hasattr(self,"centroids_"):
            raise RuntimeError("This KMeans instance is not fitted yet")
        X=np.asarray(X,dtype=float)
        if X.ndim !=2 or X.shape[1]!=self.centroids.shape[1]:
            raise ValueError(f"Expected 2D array with {self.centroids.shape[1]} features")
        return assign_clusters(X,self.centroids)


