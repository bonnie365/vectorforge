import numpy as np
from vectorforge.metrics import dot_product, euclidean_distance, cosine_similarity

class FlatIndex :
    def __init__(self,dim,metric = 'cosine') :
        self.dim = dim
        self.metric = metric
        self.vectors = []
        self.ids = []
        if(metric not in ['cosine','euclidean','dot']):
            raise ValueError("Unsupported metric")
    def insert(self,vector,vec_id) :
        arr = np.asarray(vector,dtype = np.float32)
        if(len(arr) != self.dim) :
            raise ValueError(" Vector dimension does not match index dimension")
        if(vec_id in self.ids) :
            raise ValueError(" Vector ID already exists in index")
        self.vectors.append(arr)
        self.ids.append(vec_id)
    
    def bulk_insert(self,vectors,ids) :
        if(len(vectors) != len(ids)) :
            raise ValueError("Number of vectors and IDs must match")
        for vec,vec_id in zip(vectors,ids) :
            self.insert(vec,vec_id)

    def search(self,query_vector,k) :
        q = np.asarray(query_vector,dtype = np.float32)
        if(len(q) != self.dim) :
            raise ValueError(" Query vector dimension does not match index dimension")
        results = []
        for vec,vec_id in zip(self.vectors,self.ids) :
            if self.metric == "cosine" :
                score = cosine_similarity(q,vec)
            elif self.metric == "euclidean" :
                score = euclidean_distance(q,vec)
            elif self.metric == "dot" :
                score = dot_product(q,vec)
            else : 
                raise ValueError("Unsupported metric")
            results.append((vec_id,score))
            
        results.sort(key = lambda x : x[1],reverse = (self.metric != "euclidean"))
        return results[:k]
     

