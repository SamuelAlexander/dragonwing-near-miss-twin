"""From YOLOX's raw outputs to boxes: only the few cells above the threshold are worked out."""
import numpy as np

SHAPE, STRIDES = (544, 960), (8, 16, 32)


def cells(shape=SHAPE):
    """Grid position and stride of every output row, in the order the network lists them."""
    out = []
    for s in STRIDES:
        y, x = np.mgrid[: shape[0] // s, : shape[1] // s]
        out.append(np.stack((x.ravel(), y.ravel(), np.full(x.size, s)), 1))
    return np.concatenate(out).astype(np.float32)


CELLS = cells()


def corners(offset, size, rows):
    """x0 y0 x1 y1 in network pixels for the given output rows."""
    c = CELLS[rows]
    mid, half = (offset + c[:, :2]) * c[:, 2:], np.exp(size) * c[:, 2:] / 2
    return np.concatenate((mid - half, mid + half), 1)


def nms(box, score, kind, limit):
    """Rows to keep, best first; boxes of different kinds never remove each other."""
    order, keep = np.argsort(-score), []
    area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        w = np.minimum(box[i, 2], box[rest, 2]) - np.maximum(box[i, 0], box[rest, 0])
        h = np.minimum(box[i, 3], box[rest, 3]) - np.maximum(box[i, 1], box[rest, 1])
        both = np.maximum(w, 0) * np.maximum(h, 0)
        order = rest[(both <= limit * (area[i] + area[rest] - both)) | (kind[rest] != kind[i])]
    return keep


def detections(offset, size, score, kind, scale, floor=0.10, limit=0.65):
    """One frame's float outputs as (kinds, scores, boxes in camera pixels)."""
    rows = np.flatnonzero(score >= floor)
    box, s, k = corners(offset[rows], size[rows], rows), score[rows], kind[rows]
    keep = nms(box, s, k, limit)
    return k[keep], s[keep], box[keep] * scale
