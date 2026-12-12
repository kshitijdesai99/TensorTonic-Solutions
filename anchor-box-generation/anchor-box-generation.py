def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    # Write code here
    #0 . Initialize anchors
    anchors = []
    
    # 1. Calculate the stride
    stride = image_size / feature_size

    for i in range(feature_size):
        for j in range(feature_size):    
            # 2. Calculate the center of each grid cell
            c_x = (j + 0.5) * stride
            c_y = (i + 0.5) * stride
    
            # 3. Calculate the width and height for each scale and aspect ratio
            for s in scales:
                for r in aspect_ratios:
                    w = s * r ** 0.5
                    h = s / r ** 0.5
            
                    # 4. Generate bounding box coordinates
                    x_1 = c_x - w / 2
                    y_1 = c_y - h / 2
                    x_2 = c_x + w / 2
                    y_2 = c_y + h / 2

                    anchors.append([x_1, y_1, x_2, y_2])

    return anchors
                    
    