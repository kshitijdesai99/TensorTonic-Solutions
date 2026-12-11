import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here

    # # Loop Implementation
    
    # #1. Initialize the output matrix
    # row_len = seq_len
    # col_len = d_model
    # output = np.zeros((row_len, col_len))

    # # 2. Iterate over the matrix
    # for pos in range(row_len):
    #     for dim in range(col_len):
    #         # 3. Calculate the denominator
    #         i = dim // 2
    #         denominator = base ** (2 * i / d_model)

    #         # 4. Calculate the angle
    #         angle = pos / denominator

    #         # 5. Apply sin or cos
    #         if dim % 2 == 0:
    #             output[pos, dim] = np.sin(angle)
    #         else:
    #             output[pos, dim] = np.cos(angle)

    # return output

    # Vectorized implementation
    # 1. Create the arrays
    positions = np.arange(0, seq_len, 1)
    dimensions = np.arange(0, d_model, 1)

    i = dimensions // 2 # i -> pair indices

    # 2. Calculate the denominator
    denominator = base ** (2 * i / d_model)

    # 3. Calculate the angle matrix
    # positions:   (seq_len, 1)
    # denominator: (1, d_model) implicitly
    # Broadcasting produces (seq_len, d_model)
    positions = positions.reshape(-1, 1)
    angles = positions/denominator

    #4. Initialize the output matrix
    output = np.zeros((seq_len, d_model))

    #5. Apply sine and cosine
    output[:, ::2] = np.sin(angles[:, 0::2]) # select all rows and even colums - ::2
    output[:, 1::2] = np.cos(angles[:, 1::2]) 

    return output
    
            
            