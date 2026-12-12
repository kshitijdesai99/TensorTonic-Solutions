import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here
    #1. Convert x into numpy array
    x = np.asarray(x, dtype = float)
    
    #2. Initialize rng using np.random.default_rng() if it is None
    if rng is None:
        #3. Generate random values using rng.random(x.shape)
        rnd_vals = np.random.random(x.shape)
    else:
        rnd_vals = rng.random(x.shape)
    
    #4. Create a boolean mask by comparing those values against p
    mask = np.where(rnd_vals < (1 - p), 1, 0) / (1 - p)
    
    #5. Multiply x by the mask divide by 1-p
    output =  x * mask 
    
    #6. Return output, dropout pattern
    return output, mask