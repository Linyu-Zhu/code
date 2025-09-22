import numpy as np

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)  # 防止溢出
    e_x = np.exp(x)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def attention_forward(Q, K, V, mask=None):
    """
    Q, K, V: shape (B, H, T, D)
    mask: shape (B, H, T, T_k)
    """
    d_k = Q.shape[-1]
    scores = np.matmul(Q, K.transpose(0,1,3,2)) / np.sqrt(d_k)  # (B, H, T, T_k)



    if mask is not None:
        scores = np.where(mask, scores, -1e9)

    attn = softmax(scores, axis=-1)  # (B, H, T, T_k)
    output = np.matmul(attn, V)      # (B, H, T, D)
    return output, attn


print(attention_forward(np.random.randn(1, 1, 10, 10), np.random.randn(1, 1, 10, 10), np.random.randn(1, 1, 10, 10)))