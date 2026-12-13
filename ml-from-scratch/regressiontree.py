#imports
import numpy as np
def variance(y):
    y=np.asarray(y,dtype=float)
    return float(np.var(y,ddof=0))

def split_dataset(X,y,feature,threshold):
    X=np.asarray(X)
    y=np.asarray(y)
    left_mask=X[:,feature]<=threshold
    right_mask=~left_mask
    return X[left_mask],y[left_mask],X[right_mask],y[right_mask]

def best_split(X,y):
    X=np.asarray(X,dtype=float)
    y=np.asarray(y,dtype=float)
    n_samples,n_features=X.shape
    if n_samples<2:
        return None
    parent_variance=variance(y)
    best_gain=0.0
    best_feature=None
    best_threshold=None
    for feature in range(n_features):
        distinct_vals=np.unique(X[:,feature])
        if distinct_vals.size<2:
            continue

        candidate_thresholds=(distinct_vals[:-1]+distinct_vals[1:])/2.0
        for threshold in candidate_thresholds:
            _,y_left,_,y_right=split_dataset(X,y,feature,threshold)
            if y_left.size ==0 or y_right.size==0:
                continue
            n_left=y_left.size
            n_right=y_right.size
            weighted_child_variance=float(((n_left/n_samples)*variance(y_left) + (n_right/n_samples) * variance(y_right)))
            gain=float(parent_variance-weighted_child_variance)
            if gain >best_gain:
                best_gain=gain
                best_feature=int(feature)
                best_threshold=float(threshold)
    if best_gain<=0.0 or best_feature is None:
        return None
    return best_feature,best_threshold,float(best_gain)

class Node:
    def __init__(self,feature=None,threshold=None,left=None,right=None,value=None,n_samples=0):
        self.feature=feature
        self.threshold=threshold
        self.left=left
        self.right=right
        self.value=value
        self.n_samples=n_samples

    @property
    def is_leaf(self):
        return self.left is None
    @staticmethod
    def build_tree(X,y,depth,max_depth,min_samples_split):
        X=np.asarray(X,dtype=float)
        y=np.asarray(y,dtype=float)
        n_samples=y.shape[0]
        leaf_value=float(np.mean(y)) if n_samples>0 else 0.0
        if((max_depth is not None and depth >=max_depth) or n_samples<min_samples_split or variance(y)==0.0):
            return Node(value=leaf_value,n_samples=n_samples)

        split=best_split(X,y)

        if split is None:
            return Node(value=leaf_value,n_samples=n_samples)
        feature,threshold,_ =split
        X_left,y_left,X_right,y_right=split_dataset(X,y,feature,threshold)
        if y_left.size==0 or y_right.size==0:
            return Node(value=leaf_value,n_samples=n_samples)

        left_child= Node.build_tree(X_left,y_left,depth+1,max_depth=max_depth,min_samples_split=min_samples_split)
        right_child=Node.build_tree(X_right,y_right,depth+1,max_depth=max_depth,min_samples_split=min_samples_split)
        return Node(feature=feature,threshold=threshold,left=left_child,right=right_child,value=leaf_value,n_samples=n_samples)


class DecisionTreeRegressor:
    def __init__(self,max_depth=None,min_samples_split=2):
        if max_depth is not None and max_depth<0:
            raise ValueError("max-depth must be non-neagtive or none")
        if min_samples_split<2:
            raise ValueError("min_samples_split must be atleast 2")
        self.max_depth=max_depth
        self.min_samples_split=min_samples_split

    def fit(self,X,y):
        X=np.asarray(X,dtype=float)
        y=np.asarray(y,dtype=float)
        if X.ndim != 2:
            raise ValueError(f"Explected 2D array for X")
        if y.ndim !=1:
            raise ValueError("Expected 1D array for y")
        if X.shape[0]!=y.shape[0]:
            raise ValueError("X and y must have same number of samples")

        self.n_features_=X.shape[1]
        self.root_=Node.build_tree(X,y,depth=0,max_depth=self.max_depth,min_samples_split=self.min_samples_split)
        return self

    def _predict_rows(self,row,node):
        while node.left is not None:
            if row[node.feature] <=node.threshold:
                node=node.left
            else:
                node=node.right
        return node.value

    def predict(self,X):
        if not hasattr(self,"root_"):
            raise RuntimeError("This DecisionTreeRegressor instance not fitted yet")
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_:
            raise ValueError(f"Expected 2D array with {self.n_features_} features")
        return np.array([self._predict_rows(row,self.root_) for row in X])
    def _format_node(self,node,indent="",branch="Root"):
        if node.left is None:
            return [f"{indent}{branch}: Leaf(n={node.n_samples},value={node.value:.4f})"]
        
        lines=[f"{indent}{branch}:[X[:,{node.feature}] <={node.threshold:.4f}]"
               f"(n={node.n_samples},mean={node.value:.4f})"]
        child_indent=indent+"   "
        lines.extend(self._format_node(node.left,child_indent,"True "))
        lines.extend(self._format_node(node.right,child_indent,"False "))
        return lines
    def print_tree(self):
        if not hasattr(self,"root_"):
            raise RuntimeError("This DecisionTreeRegressor instance has not been fitted yet")
        print("\n".join(self._format_node(self.root_)))

