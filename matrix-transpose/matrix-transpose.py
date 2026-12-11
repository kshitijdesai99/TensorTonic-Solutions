import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    cols = len(A[0])
    rows = len(A)
    output = np.zeros((cols, rows))

    for row_index in range(rows):
        for col_index in range(cols):
            output[col_index, row_index] = A[row_index][col_index]

    return output