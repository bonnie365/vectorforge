import numpy as np

def dot_product(a,b) :
    return float(np.dot(a,b))

def euclidean_distance(a,b) :
    return float(np.linalg.norm(a-b))

def cosine_similarity(a,b) :
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if(norm_a == 0 or norm_b ==0) :
        return 0.0
    return float(np.dot(a,b)/(norm_a *norm_b))
