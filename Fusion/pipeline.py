"""Вычислительная часть. Эталонная разметка не используется."""
import cv2

from tracker import describe, track


def extract(stack, method, detector_model=None, candidate_limit=0.4):
    cv2.setNumThreads(1)
    if method == "fusion":
        from fusion import prepare, predict as filter_lines
        lines = filter_lines(prepare(stack), detector_model, threshold=candidate_limit)
    elif method == "hessian":
        from ridge import detect
        lines = detect(stack)
    else:
        from detector import detect
        lines = detect(stack, method)
    return lines, [describe(image, paths) for image, paths in zip(stack, lines)]


def predict(stack, config, models):
    paths, features = extract(stack, config["detector"], models.get("filter"),
                              config.get("candidate_limit", 0.4))
    return track(paths, features, model=models.get("link"), **config["tracking"])
