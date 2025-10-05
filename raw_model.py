import numpy as np
def sigmoid(z):
    g=1/(1+np.exp(-z))
    return g
W1_tmp = np.array( [[-8.93,  0.29, 12.9 ], [-0.1,  -7.32, 10.81]] )
b1_tmp = np.array( [-9.82, -9.28,  0.96] )
W2_tmp = np.array( [[-31.18], [-27.59], [-32.56]] )
b2_tmp = np.array( [15.41] )
def Dense(a_in,w,b):
    unit=w.shape[1]
    a_out=np.zeros(unit)
    for i in range(unit):
        W=w[:,i]
        f=np.dot(W,a_in)+b[i]
        g=sigmoid(f)
        a_out[i]=g
    return a_out
def Dense_2(a_in,w,b):
    z=np.matmul(a_in,w)+b
    a_out=sigmoid(z)
    return a_out
def Sequential(a_in,w1,b1,w2,b2):
    a1=Dense(a_in,w1,b1)
    a2=Dense(a1,w2,b2)
    return a2
def prediction(x,w1,b1,w2,b2):
    m=x.shape[0]
    p=np.zeros((m,1))
    for i in  range(m):
        p[i]=Sequential(x[i],w1,b1,w2,b2)
    return p
print(prediction(np.array([[200,17]]),W1_tmp,b1_tmp,W2_tmp,b2_tmp))