"""Theo dõi Dice cao nhất và ngưỡng cải thiện để dừng huấn luyện."""

from __future__ import annotations

import math


class EarlyStopping:
    """Dừng sau patience epoch không tăng quá min_delta so với mốc gần nhất.

    best_score/is_best dùng để lưu checkpoint cao nhất, độc lập với
    reference_score dùng đặt lại bộ đếm chờ. min_delta=0 giữ cách dừng cũ.
    """

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError("early_stopping_patience phải >= 1")
        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("early_stopping_min_delta phải hữu hạn và >= 0")
        self.patience = patience
        self.min_delta = min_delta
        self.best_score: float | None = None
        self.reference_score: float | None = None
        self.bad_epochs = 0
        self.is_best = False

    def update(self, score: float) -> bool:
        """Nhận Dice của epoch vừa xong; trả True khi cần dừng."""
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("Val Dice phải hữu hạn; kiểm tra dữ liệu và model")

        # Mọi mức tăng Dice đều được ghi nhận để giữ checkpoint tốt nhất.
        self.is_best = self.best_score is None or score > self.best_score
        if self.is_best:
            self.best_score = score

        # Các cải thiện nhỏ được cộng dồn so với mốc cải thiện đáng kể gần nhất.
        if self.reference_score is None or score > self.reference_score + self.min_delta:
            self.reference_score = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience
