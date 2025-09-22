def simulate_kv_cache(num_blocks, block_size, num_heads, dim):
    """
    模拟 KV Cache 为多个 blocks
    """
    K_cache = np.random.randn(num_blocks, num_heads, block_size, dim)
    V_cache = np.random.randn(num_blocks, num_heads, block_size, dim)
    return K_cache, V_cache

def gather_kv_blocks(block_table, K_cache, V_cache):
    """
    根据 block_table 选择多个 blocks 拼接起来
    block_table: [token_index -> list of block indices]
    返回拼接后的 K, V: (B, H, T_k, D)
    """
    B = len(block_table)
    num_heads = K_cache.shape[1]
    D = K_cache.shape[-1]
    gathered_K = []
    gathered_V = []

    for b in range(B):
        k_blocks = [K_cache[idx] for idx in block_table[b]]
        v_blocks = [V_cache[idx] for idx in block_table[b]]
        gathered_K.append(np.concatenate(k_blocks, axis=1))  # (H, T_k, D)
        gathered_V.append(np.concatenate(v_blocks, axis=1))  # (H, T_k, D)

    return np.stack(gathered_K), np.stack(gathered_V)  # (B, H, T_k, D)
