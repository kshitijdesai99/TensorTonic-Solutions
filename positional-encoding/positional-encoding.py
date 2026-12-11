import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    #1. Initialize the output matrix
    row_len = seq_len
    col_len = d_model
    output = np.zeros((row_len, col_len))

    # 2. Iterate over the matrix
    for pos in range(row_len):
        for dim in range(col_len):
            # 3. Calculate the denominator
            i = dim // 2
            denominator = base ** (2 * i / d_model)

            # 4. Calculate the angle
            angle = pos / denominator

            # 5. Apply sin or cos
            if dim % 2 == 0:
                output[pos, dim] = np.sin(angle)
            else:
                output[pos, dim] = np.cos(angle)

    return output
                
            
            