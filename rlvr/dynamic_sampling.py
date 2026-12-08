"""Online Dynamic Sampling of DAPO as a pure-Python batch planner.

`gpu/dynamic_sampling.py` gọi đúng lớp này bên trong GRPOTrainer: mỗi vòng sinh, trainer đưa
reward từng nhóm vào `offer`, hỏi `done` để biết có cần sinh thêm prompt mới không, rồi lấy
`take` để ghép batch huấn luyện. Lớp không biết gì về tensor hay model, nên chấm được trên CPU.
"""

import math


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Trả True nếu nhóm có tín hiệu học (signal group), xem slide 57 và 62.

    rewards là list số hữu hạn, dài ít nhất 2; tol hữu hạn và không âm.
    Không nhận bool. Ngoài miền gây ValueError. Nhóm có tín hiệu khi
    max(rewards) - min(rewards) > tol, tức advantage theo nhóm không
    đồng loạt bằng 0. Ví dụ [1, 0, 0, 1] cho True, [1, 1, 1, 1] cho False.
    """
    if not isinstance(rewards, list) or len(rewards) < 2 or any(not _is_finite_number(r) for r in rewards):
        raise ValueError("rewards phải là list gồm ít nhất 2 số hữu hạn.")
    if not _is_finite_number(tol) or tol < 0.0:
        raise ValueError("tol phải là số hữu hạn không âm.")
    vals = [float(r) for r in rewards]
    return max(vals) - min(vals) > float(tol)


class DynamicSampler:
    """Gom nhóm có tín hiệu cho đến khi đủ `need` nhóm hoặc hết `max_rounds` vòng sinh.

    need và max_rounds là int dương (không nhận bool); tol hữu hạn, không âm như ở
    is_signal_group. Ngoài miền gây ValueError.
    Thuộc tính công khai:
      need              số nhóm cần cho một batch huấn luyện
      rounds            số lần `offer` đã được gọi
      groups_generated  tổng số nhóm đã nhận qua mọi vòng
    Một vòng là một lần trainer sinh completion cho một loạt prompt.
    """

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        if type(need) is not int or need <= 0:
            raise ValueError("need phải là int dương.")
        if type(max_rounds) is not int or max_rounds <= 0:
            raise ValueError("max_rounds phải là int dương.")
        if not _is_finite_number(tol) or tol < 0.0:
            raise ValueError("tol phải là số hữu hạn không âm.")
        self.need = need
        self.max_rounds = max_rounds
        self.tol = float(tol)
        self.rounds = 0
        self.groups_generated = 0
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward của các nhóm trong một vòng, trả chỉ số toàn cục của nhóm được giữ.

        Chỉ số toàn cục đánh liên tiếp qua các vòng: vòng đầu 0..k-1, vòng sau tiếp
        từ k. Nhóm có tín hiệu được giữ theo thứ tự đến cho tới khi đủ need; nhóm
        zero-std được nhớ làm dự phòng. Gọi sau khi `done()` đã True gây
        RuntimeError. Danh sách rỗng là một vòng hợp lệ không có nhóm nào.
        """
        if self.done():
            raise RuntimeError("DynamicSampler đã xong, không thể gọi offer thêm.")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards phải là list các nhóm reward.")

        signals = [is_signal_group(group, self.tol) for group in group_rewards]
        base_idx = self.groups_generated
        added: list[int] = []
        for offset, has_signal in enumerate(signals):
            global_idx = base_idx + offset
            if has_signal:
                if len(self._kept) < self.need:
                    self._kept.append(global_idx)
                    added.append(global_idx)
            else:
                self._spare.append(global_idx)

        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return added

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        return len(self._kept) >= self.need or self.rounds >= self.max_rounds

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu để đủ need (không âm)."""
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        """Trả kế hoạch ghép batch, chỉ gọi được khi done() là True (nếu không: RuntimeError).

        Kết quả là dict mới:
          kept     chỉ số toàn cục của tối đa need nhóm có tín hiệu, theo thứ tự đến
          filled   chỉ số nhóm zero-std bù vào cho đủ need, theo thứ tự đến;
                   rỗng khi kept đã đủ. Nếu tổng nhóm đã thấy vẫn chưa đủ need,
                   trả ít hơn need và để trainer báo lỗi.
          rounds, groups_generated, need   như thuộc tính
          signal_rate  len(kept) / need
        Ví dụ need=2, vòng 1 [[1,1],[0,1]], vòng 2 [[0,0],[1,0]] cho kept [1, 3],
        filled [], rounds 2, groups_generated 4.
        """
        if not self.done():
            raise RuntimeError("DynamicSampler chưa xong, không thể gọi take.")
        needed = self.need - len(self._kept)
        filled = self._spare[:needed] if needed > 0 else []
        return {
            "kept": list(self._kept),
            "filled": list(filled),
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(self._kept) / self.need,
        }
