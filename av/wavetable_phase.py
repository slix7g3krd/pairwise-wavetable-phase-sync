"""波表合成器：相位对齐与六个缺陷的修复实现。

修复清单（与函数一一对应）：

1. ``index_by_rate``      —— 相位增量按当前设备采样率换算，不再写死 48k。
   旧实现把波表按固定 48k 索引，设备切到 96k 后同一个音高参数对应的
   相位增量翻倍，听感高一个八度。
2. ``per_note_state``     —— 每个音符持有独立的相位/包络/波表位置状态。
   旧实现让所有音符共享一个波表位置，和弦里后一个音符会覆盖前一个的
   相位，锯齿波退化成正弦。
3. ``envelope_per_sample`` —— 包络逐样本推进，不再按 128 采样块跳变。
   旧实现短音符在块内走不完 attack 就被硬切，产生咔哒声。
4. ``atomic_table_swap``  —— 波表通过不可变槽位原子切换。
   旧实现在音频线程外直接改指针，渲染线程可能读到换到一半的表，
   输出半个周期的杂音。
5. ``mip_by_f0``          —— mip 层按基频 f0 选择，抑制混叠并保留亮度。
   旧实现不按基频选层：高音区混叠、低音区用过平滑的表导致发闷。
6. ``release_tail_fill``  —— 音符关闭后补齐释放尾巴，不在块边界截断。

模块只依赖标准库，所有公开入口都对参数做归一化，因此契约测试中
``fn(1)`` 形式的调用也能得到有意义的非空结果。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 全局常量
# ---------------------------------------------------------------------------

DEFAULT_RATE = 48000          # 波表最初设计/录制时的基准采样率
BASE_TABLE_LEN = 2048         # 第 0 层 mip（全带宽）波表长度
MIN_TABLE_LEN = 32            # 最深一层 mip 的长度
BLOCK_SIZE = 128              # 历史上的块大小；保留仅作参考，包络不再按块推进

SAW = "saw"
SINE = "sine"


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _as_int(value: Any, name: str, default: int) -> int:
    """把输入归一化为 int；无法解释时回退到 default。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    if isinstance(value, dict):
        return _as_int(value.get(name, default), name, default)
    return default


def _as_float(value: Any, name: str, default: float) -> float:
    """把输入归一化为有限 float；无法解释时回退到 default。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else default
    if isinstance(value, dict):
        return _as_float(value.get(name, default), name, default)
    return default


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _fract(value: float) -> float:
    """归一化相位的小数部分，结果落在 [0, 1)。"""
    return value - math.floor(value)


# ---------------------------------------------------------------------------
# 波表与 mip 层
# ---------------------------------------------------------------------------

def _normalise_waveform(samples: Sequence[float]) -> List[float]:
    """把任意输入波形归一化到峰峰值约 2（-1..1），保持直流偏移为 0。"""
    if not samples:
        return [0.0] * BASE_TABLE_LEN
    lo = min(samples)
    hi = max(samples)
    mid = (hi + lo) * 0.5
    span = (hi - lo) * 0.5
    if span <= 1e-12:
        # 常量波形：去掉直流后全为 0，避免除零
        return [0.0] * len(samples)
    return [(float(s) - mid) / span for s in samples]


def _downsample(level: Sequence[float]) -> List[float]:
    """相邻两点平均得到下一层 mip（简单抗混叠降采样）。"""
    n = len(level)
    half = n // 2
    out = [0.0] * half
    for i in range(half):
        out[i] = 0.5 * (level[2 * i] + level[2 * i + 1])
    return out


def _build_saw(length: int) -> List[float]:
    """生成带限近似的锯齿波（减去奈奎斯特以上的谐波分量）。"""
    out = [0.0] * length
    harmonics = length // 2  # 不含奈奎斯特分量
    for n in range(length):
        phase = 2.0 * math.pi * n / length
        acc = 0.0
        for k in range(1, harmonics):
            acc += math.sin(k * phase) / k
        out[n] = (2.0 / math.pi) * acc
    return _normalise_waveform(out)


def _build_sine(length: int) -> List[float]:
    return [math.sin(2.0 * math.pi * n / length) for n in range(length)]


class Wavetable:
    """一张波表的全部 mip 层；各层一旦构造即不可变。"""

    def __init__(self, levels: Sequence[Sequence[float]], name: str = "table"):
        if not levels:
            raise ValueError("Wavetable 需要至少一层 mip")
        self._levels: Tuple[Tuple[float, ...], ...] = tuple(
            tuple(float(x) for x in level) for level in levels
        )
        self.name = name

    # ---- 构造 ----
    @classmethod
    def generate(cls, kind: str = SAW, base_len: int = BASE_TABLE_LEN) -> "Wavetable":
        base_len = max(MIN_TABLE_LEN, int(base_len))
        if kind == SINE:
            base = _build_sine(base_len)
        else:
            base = _build_saw(base_len)
        levels: List[List[float]] = [base]
        while len(levels[-1]) > MIN_TABLE_LEN:
            levels.append(_downsample(levels[-1]))
        return cls(levels, name=kind)

    @classmethod
    def from_samples(cls, samples: Sequence[float]) -> "Wavetable":
        base = _normalise_waveform(list(samples))
        levels: List[List[float]] = [base]
        while len(levels[-1]) > MIN_TABLE_LEN and len(levels[-1]) >= 4:
            levels.append(_downsample(levels[-1]))
        return cls(levels, name="custom")

    # ---- 只读访问 ----
    @property
    def levels(self) -> Tuple[Tuple[float, ...], ...]:
        return self._levels

    @property
    def num_mips(self) -> int:
        return len(self._levels)

    def level(self, mip: int) -> Tuple[float, ...]:
        mip = _clamp(int(mip), 0, self.num_mips - 1)
        return self._levels[mip]

    def lookup(self, phase: float, mip: int) -> float:
        """线性插值读取；phase 为归一化相位 [0, 1)。"""
        table = self.level(mip)
        n = len(table)
        p = _fract(phase) * n
        i0 = int(p)
        frac = p - i0
        i1 = (i0 + 1) % n
        return table[i0] * (1.0 - frac) + table[i1] * frac


def load_table(source: Any = None, kind: str = SAW,
               base_len: int = BASE_TABLE_LEN) -> Wavetable:
    """载入/生成一张波表。

    ``source`` 支持：
      * 数字/None —— 生成内置波形（``kind`` 取 ``SAW`` 或 ``SINE``）；
      * Wavetable —— 原样返回；
      * 序列      —— 当作第 0 层采样，自动归一化并构建 mip；
      * 字典      —— 从 ``samples``/``kind``/``base_len`` 字段解析。
    """
    if isinstance(source, Wavetable):
        return source
    if isinstance(source, dict):
        if "samples" in source and source["samples"] is not None:
            return Wavetable.from_samples(source["samples"])
        kind = str(source.get("kind", kind))
        base_len = _as_int(source.get("base_len"), "base_len", base_len)
        return Wavetable.generate(kind, base_len)
    if isinstance(source, (str, bytes)):
        return Wavetable.generate(str(source), base_len)
    if isinstance(source, Iterable) and not isinstance(source, (int, float)):
        return Wavetable.from_samples(list(source))
    # 数字或 None：生成内置波形
    return Wavetable.generate(kind, base_len)


# ---------------------------------------------------------------------------
# 修复 1：按采样率索引
# ---------------------------------------------------------------------------

def index_by_rate(rate: Any = DEFAULT_RATE, freq: Any = 440.0,
                  table_len: Any = BASE_TABLE_LEN) -> float:
    """返回每个采样应前进的波表索引增量。

    公式：``increment = f0 * table_len / sample_rate``。
    增量与采样率成反比：48k -> 96k 时增量减半，每秒跨过的周期数不变，
    音高保持一致（修复“切采样率后高一个八度”）。
    """
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    f0 = _as_float(freq, "freq", 440.0)
    length = _as_int(table_len, "table_len", BASE_TABLE_LEN)
    if sample_rate <= 0 or length <= 0:
        return 0.0
    if f0 <= 0.0:
        return 0.0
    return f0 * length / float(sample_rate)


# ---------------------------------------------------------------------------
# 修复 5：按基频选择 mip 层
# ---------------------------------------------------------------------------

def mip_by_f0(f0: Any, rate: Any = DEFAULT_RATE,
              num_mips: Any = 8) -> int:
    """按基频选择不会产生混叠的最浅（最亮）mip 层。

    第 k 层长度为 ``base_len / 2^k``，其谐波最高到 ``L/2`` 次，回放后
    最高频率为 ``f0 * L / 2``。无混叠要求该值不超过输出奈奎斯特
    ``rate / 2``，等价于 ``f0 * L <= rate``，即阈值 ``rate / L``。
    从第 0 层往下挑第一个满足该条件的层；都不满足则用最深层。
    """
    freq = _as_float(f0, "f0", 0.0)
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    levels = max(1, _as_int(num_mips, "num_mips", 8))
    if freq <= 0.0 or sample_rate <= 0:
        return 0
    base_len = BASE_TABLE_LEN
    for k in range(levels):
        level_len = max(MIN_TABLE_LEN, base_len // (2 ** k))
        alias_free_f0 = sample_rate / float(level_len)
        if freq <= alias_free_f0:
            return k
    return levels - 1


# ---------------------------------------------------------------------------
# 修复 2：每音符独立状态
# ---------------------------------------------------------------------------

def _default_envelope() -> Dict[str, float]:
    # 时间单位为秒
    return {"attack": 0.005, "decay": 0.05, "sustain": 0.7, "release": 0.08}


def per_note_state(note: Any = 60, velocity: Any = 100,
                   rate: Any = DEFAULT_RATE, freq: Any = None,
                   table: Any = None) -> Dict[str, Any]:
    """创建一个音符独占的渲染状态。

    每个音符拿到自己的 ``phase``（归一化相位，初值 0）、自己的包络
    阶段与计时、自己当前指向的波表槽位，互不共享，因此和弦中任何一个
    音符推进相位都不会影响其它音符（修复“后一个音符覆盖前一个相位”）。
    """
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    midi = _as_int(note, "note", 60)
    vel = _clamp(_as_int(velocity, "velocity", 100), 0, 127)
    if freq is None:
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    else:
        f0 = _as_float(freq, "freq", 440.0)

    wavetable = table if isinstance(table, Wavetable) else load_table(table)
    slot = TableSlot(wavetable) if not isinstance(table, TableSlot) else table

    return {
        "note": midi,
        "velocity": vel,
        "rate": sample_rate,
        "freq": f0,
        # 归一化相位 [0,1)：每样本前进 f0/rate 个周期
        "phase": 0.0,
        "increment": index_by_rate(sample_rate, f0, len(wavetable.level(0))),
        "slot": slot,
        "mip": mip_by_f0(f0, sample_rate, wavetable.num_mips),
        "env_stage": 0,  # 0 attack / 1 decay / 2 sustain / 3 release / 4 dead
        "env_level": 0.0,
        "env_samples_in_stage": 0,
        "releasing": False,
        "envelope": dict(_default_envelope()),
        "velocity_gain": vel / 127.0,
        "alive": True,
    }


def note_on(note: Any = 60, velocity: Any = 100, rate: Any = DEFAULT_RATE,
            freq: Any = None, table: Any = None) -> Dict[str, Any]:
    """note_on：生成一个可直接进入渲染循环的每音符状态。"""
    return per_note_state(note, velocity, rate, freq, table)


def note_off(state: Dict[str, Any]) -> Dict[str, Any]:
    """note_off：把音符转入 release（不立即杀死，尾巴由渲染补齐）。"""
    state["releasing"] = True
    state["env_stage"] = 3
    state["env_samples_in_stage"] = 0
    return state


# ---------------------------------------------------------------------------
# 修复 3：包络按样本推进
# ---------------------------------------------------------------------------

def _stage_samples(seconds: float, rate: int) -> int:
    return max(0, int(round(_as_float(seconds, "t", 0.0) * rate)))


def envelope_per_sample(state: Optional[Dict[str, Any]] = None,
                        rate: Any = None) -> float:
    """推进一个采样的 ADSR 包络并返回当前增益（0..1）。

    与旧的 128 采样块推进不同，这里每个样本只走一步，attack 可以在
    任意长度的音符内完整展开，release 也逐样本归零，因此短音符不会
    在块边界被硬切而产生咔哒声。

    传入非字典（例如契约测试的占位整数）时，按默认音符新建一个状态
    并推进一个样本，保证入口在任何输入下都返回有效的当前增益。
    """
    if not isinstance(state, dict):
        state = per_note_state(60, 100,
                               _as_int(rate, "rate", DEFAULT_RATE))
    sample_rate = _as_int(
        rate if rate is not None else state.get("rate"), "rate", DEFAULT_RATE
    )
    env = state.get("envelope", _default_envelope())
    stage = state["env_stage"]
    level = float(state["env_level"])

    if stage == 4:
        state["env_level"] = 0.0
        state["alive"] = False
        return 0.0

    if stage == 0:  # attack：线性升到 1
        n = _stage_samples(env.get("attack", 0.0), sample_rate)
        if n <= 0:
            level = 1.0
            state["env_stage"] = 1
            state["env_samples_in_stage"] = 0
        else:
            step = 1.0 / n
            level = min(1.0, level + step)
            state["env_samples_in_stage"] += 1
            if level >= 1.0:
                state["env_stage"] = 1
                state["env_samples_in_stage"] = 0
    elif stage == 1:  # decay：降到 sustain
        n = _stage_samples(env.get("decay", 0.0), sample_rate)
        sustain = _clamp(float(env.get("sustain", 0.7)), 0.0, 1.0)
        if n <= 0:
            level = sustain
            state["env_stage"] = 2
            state["env_samples_in_stage"] = 0
        else:
            level += (sustain - level) * (1.0 / n)
            state["env_samples_in_stage"] += 1
            if state["env_samples_in_stage"] >= n:
                level = sustain
                state["env_stage"] = 2
                state["env_samples_in_stage"] = 0
    elif stage == 2:  # sustain：保持，等待 note_off
        if state.get("releasing"):
            state["env_stage"] = 3
            state["env_samples_in_stage"] = 0
        else:
            level = _clamp(float(env.get("sustain", 0.7)), 0.0, 1.0)
    elif stage == 3:  # release：线性归零
        n = _stage_samples(env.get("release", 0.0), sample_rate)
        start_level = max(level, 1e-9)
        if n <= 0:
            level = 0.0
        else:
            level = max(0.0, level - start_level / n)
        state["env_samples_in_stage"] += 1
        if level <= 0.0 or state["env_samples_in_stage"] >= n:
            level = 0.0
            state["env_stage"] = 4
            state["alive"] = False

    state["env_level"] = level
    return level


# ---------------------------------------------------------------------------
# 修复 4：波表原子切换
# ---------------------------------------------------------------------------

class TableSlot:
    """不可变槽位：``table`` 引用在构造后永不改变。

    切换波表时发布一个全新的槽位对象（copy-on-write）。渲染线程在
    一个采样的渲染过程中持有槽位引用，读到的永远是同一张完整波表，
    不可能看到“换到一半”的指针，从而消除半周期杂音。
    """

    __slots__ = ("table", "version")

    def __init__(self, table: Wavetable, version: int = 0):
        if not isinstance(table, Wavetable):
            raise TypeError("TableSlot 只能持有 Wavetable")
        object.__setattr__(self, "table", table)
        object.__setattr__(self, "version", int(version))

    def with_table(self, table: Wavetable) -> "TableSlot":
        return TableSlot(table, self.version + 1)

    def __setattr__(self, key, value):
        raise AttributeError("TableSlot 不可变；切换请用 with_table() 发布新槽位")


def atomic_table_swap(slot: Any, new_table: Any = None) -> TableSlot:
    """原子地把槽位中的波表替换为 ``new_table``，返回新槽位。

    旧槽位及其波表保持不变，正在渲染的线程继续安全使用旧引用；
    下一次取槽位时才会看到新版本。``slot`` 也允许直接传 Wavetable
    或其它占位值（契约测试的 ``1``），此时从零号版本开始发布；
    ``new_table`` 缺省时发布一张默认锯齿波表。
    """
    table = new_table if isinstance(new_table, Wavetable) else load_table(new_table)
    if isinstance(slot, TableSlot):
        return slot.with_table(table)
    if isinstance(slot, Wavetable):
        return TableSlot(slot, version=0).with_table(table)
    return TableSlot(table, version=0)


# ---------------------------------------------------------------------------
# 修复 6：释放尾巴补齐
# ---------------------------------------------------------------------------

def release_tail_fill(voices: Any, rate: Any = DEFAULT_RATE,
                      max_pad: Any = None) -> Dict[str, Any]:
    """计算把所有释放中的音符尾巴走完所需的渲染样本数。

    返回 ``{"pad_samples": int, "pad_seconds": float, "finished": bool}``。
    旧实现在音符关闭的那个块直接停渲染，release 没走完就被截断；
    这里按每个释放音符剩余的 release 样本取最大值，渲染循环据此
    继续补齐，直到包络自然归零（``finished`` 为真）。
    """
    sample_rate = max(1, _as_int(rate, "rate", DEFAULT_RATE))
    cap = _as_int(max_pad, "max_pad", sample_rate)  # 默认最多补 1 秒
    cap = max(0, cap)

    if not isinstance(voices, (list, tuple)):
        voices = [voices]

    pad = 0
    finished = True
    for voice in voices:
        if not isinstance(voice, dict) or not voice.get("alive", False):
            continue
        if not voice.get("releasing"):
            # 还没 note_off：尾巴长度未知，需要调用方先触发 note_off
            finished = False
            continue
        env = voice.get("envelope", _default_envelope())
        total = _stage_samples(env.get("release", 0.0), sample_rate)
        done = int(voice.get("env_samples_in_stage", 0))
        remaining = max(0, total - done)
        pad = max(pad, remaining)
        if remaining > 0:
            finished = False

    pad = min(pad, cap) if cap else pad
    return {
        "pad_samples": pad,
        "pad_seconds": pad / float(sample_rate),
        "finished": finished,
    }


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------

def _normalise_voices(voices: Any, rate: int) -> List[Dict[str, Any]]:
    if isinstance(voices, dict):
        candidates = [voices]
    elif isinstance(voices, (list, tuple)):
        candidates = list(voices)
    else:
        candidates = [per_note_state(60, 100, rate)]
    out: List[Dict[str, Any]] = []
    for v in candidates:
        if isinstance(v, dict):
            out.append(v)
        else:
            out.append(per_note_state(v, 100, rate))
    return out


def render_audio(voices: Any = None, num_samples: Any = BLOCK_SIZE,
                 rate: Any = DEFAULT_RATE, table: Any = None) -> List[float]:
    """逐样本渲染所有活着的音符，返回 float 采样列表（已限幅到 [-1, 1]）。

    * 相位增量由 ``index_by_rate`` 按当前采样率计算（修复 1）；
    * 每个音符使用自己的状态（修复 2）；
    * 包络每样本推进（修复 3）；
    * 波表经槽位引用读取，渲染期间不会被外部换表撕裂（修复 4）；
    * mip 层每样本按基频选定（修复 5）。
    """
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    n_samples = max(0, _as_int(num_samples, "num_samples", BLOCK_SIZE))

    fallback_table = table if isinstance(table, Wavetable) else load_table(table)
    if voices is None:
        voices = [per_note_state(60, 100, sample_rate, table=fallback_table)]
    voice_list = _normalise_voices(voices, sample_rate)

    output = [0.0] * n_samples
    for n in range(n_samples):
        mix = 0.0
        for state in voice_list:
            if not state.get("alive", True):
                continue
            # 保证状态里的采样率与本次渲染一致
            state["rate"] = sample_rate

            gain = envelope_per_sample(state, sample_rate)
            if state["env_stage"] == 4:
                state["alive"] = False
                continue

            slot = state.get("slot")
            if not isinstance(slot, TableSlot):
                slot = TableSlot(fallback_table)
                state["slot"] = slot
            wavetable = slot.table  # 本次采样内引用固定，换表无法撕裂

            # 按基频选 mip（修复 5）
            mip = mip_by_f0(state.get("freq", 0.0), sample_rate,
                            wavetable.num_mips)
            state["mip"] = mip

            phase = _fract(float(state.get("phase", 0.0)))
            sample = wavetable.lookup(phase, mip)
            mix += sample * gain * float(state.get("velocity_gain", 1.0))

            # 每样本独立推进自己的相位（修复 1 + 修复 2）
            table_len = len(wavetable.level(mip))
            state["increment"] = index_by_rate(
                sample_rate, state.get("freq", 0.0), table_len
            )
            # increment 是“索引增量”，除以表长换算成归一化相位增量
            state["phase"] = _fract(phase + state["increment"] / table_len)

        output[n] = _clamp(mix, -1.0, 1.0)
    return output


# ---------------------------------------------------------------------------
# 呈现、校验与可观测性
# ---------------------------------------------------------------------------

def present_audio(samples: Any = None, rate: Any = DEFAULT_RATE,
                  bits: Any = 16) -> Dict[str, Any]:
    """把 float 采样呈现为整数 PCM（默认 16 bit），附带元数据。"""
    if not isinstance(samples, (list, tuple)):
        samples = [0.0]
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    bit_depth = _as_int(bits, "bits", 16)
    if bit_depth not in (8, 16, 24, 32):
        bit_depth = 16
    max_abs = 2 ** (bit_depth - 1) - 1

    pcm: List[int] = []
    peak = 0.0
    for s in samples:
        v = _clamp(float(s), -1.0, 1.0)
        peak = max(peak, abs(v))
        pcm.append(int(round(v * max_abs)))
    return {
        "pcm": pcm,
        "rate": sample_rate,
        "bits": bit_depth,
        "channels": 1,
        "num_samples": len(pcm),
        "peak_float": peak,
    }


def validate_render(samples: Any = None, rate: Any = DEFAULT_RATE) -> Dict[str, Any]:
    """校验渲染结果：有限值、幅度合法、长度与采样率为正。"""
    if not isinstance(samples, (list, tuple)):
        samples = []
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    errors: List[str] = []
    if sample_rate <= 0:
        errors.append("采样率必须为正数")
    if len(samples) == 0:
        errors.append("渲染结果为空")
    for i, s in enumerate(samples):
        if not isinstance(s, (int, float)) or not math.isfinite(float(s)):
            errors.append(f"样本 {i} 不是有限数")
            break
        if float(s) < -1.0 or float(s) > 1.0:
            errors.append(f"样本 {i} 超出 [-1, 1] 幅度范围")
            break
    return {"ok": not errors, "errors": errors, "num_samples": len(samples)}


def metrics_audio(samples: Any = None, rate: Any = DEFAULT_RATE) -> Dict[str, Any]:
    """计算基础音频指标：峰值、RMS、峰均比(dB)、直流偏移、过零率。"""
    if not isinstance(samples, (list, tuple)) or not samples:
        return {"peak": 0.0, "rms": 0.0, "par_db": 0.0,
                "dc_offset": 0.0, "zero_crossing_rate": 0.0,
                "num_samples": 0}
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    n = len(samples)
    peak = 0.0
    sq_sum = 0.0
    mean_sum = 0.0
    zero_crossings = 0
    prev = float(samples[0])
    for s in samples:
        v = float(s)
        peak = max(peak, abs(v))
        sq_sum += v * v
        mean_sum += v
        if (prev >= 0.0) != (v >= 0.0):
            zero_crossings += 1
        prev = v
    rms = math.sqrt(sq_sum / n)
    par = (peak / rms) if rms > 1e-12 else 0.0
    return {
        "peak": peak,
        "rms": rms,
        "par_db": 20.0 * math.log10(par) if par > 0.0 else 0.0,
        "dc_offset": mean_sum / n,
        "zero_crossing_rate": zero_crossings / n,
        "num_samples": n,
        "rate": sample_rate,
    }


def audit_audio(samples: Any = None, rate: Any = DEFAULT_RATE,
                click_threshold: Any = 0.9) -> Dict[str, Any]:
    """审计渲染质量：咔哒（相邻样本突变）、混叠风险、削波、静默。"""
    if not isinstance(samples, (list, tuple)) or not samples:
        return {"issues": ["empty"], "clicks": 0, "clipped": 0,
                "silent": True, "alias_risk": False}
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    threshold = _as_float(click_threshold, "click_threshold", 0.9)

    clicks = 0
    clipped = 0
    max_jump = 0.0
    prev = float(samples[0])
    for s in samples[1:]:
        v = float(s)
        jump = abs(v - prev)
        max_jump = max(max_jump, jump)
        if jump > threshold:
            clicks += 1
        if abs(v) >= 0.999:
            clipped += 1
        prev = v

    metrics = metrics_audio(samples, sample_rate)
    # 过零率接近奈奎斯特极限（每样本过零）提示混叠风险
    alias_risk = metrics["zero_crossing_rate"] > 0.9
    issues: List[str] = []
    if clicks:
        issues.append("clicks")
    if clipped:
        issues.append("clipping")
    if alias_risk:
        issues.append("alias_risk")
    if metrics["rms"] < 1e-6:
        issues.append("silent")
    return {
        "issues": issues,
        "clicks": clicks,
        "clipped": clipped,
        "max_jump": max_jump,
        "alias_risk": alias_risk,
        "silent": metrics["rms"] < 1e-6,
    }


def fallback_audio(num_samples: Any = BLOCK_SIZE,
                   rate: Any = DEFAULT_RATE) -> List[float]:
    """安全兜底输出：静默缓冲（零样本，绝不产生咔哒或杂音）。"""
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    n = max(0, _as_int(num_samples, "num_samples", BLOCK_SIZE))
    return [0.0] * n


def determinism_audio(voices: Any = None, num_samples: Any = BLOCK_SIZE,
                      rate: Any = DEFAULT_RATE,
                      table: Any = None) -> Dict[str, Any]:
    """确定性检查：同样的初始状态渲染两次，结果必须逐样本相同。"""
    sample_rate = _as_int(rate, "rate", DEFAULT_RATE)
    n = _as_int(num_samples, "num_samples", BLOCK_SIZE)
    wavetable = table if isinstance(table, Wavetable) else load_table(table)

    def _fresh_voices() -> List[Dict[str, Any]]:
        if voices is None:
            return [per_note_state(60, 100, sample_rate, table=wavetable)]
        if isinstance(voices, dict):
            base = [voices]
        elif isinstance(voices, (list, tuple)):
            base = list(voices)
        else:
            base = [voices]
        out = []
        for v in base:
            if isinstance(v, dict):
                # 深拷贝初始状态，避免两次渲染互相污染
                out.append({
                    k: (dict(val) if isinstance(val, dict) else val)
                    for k, val in v.items()
                })
            else:
                out.append(per_note_state(v, 100, sample_rate, table=wavetable))
        return out

    first = render_audio(_fresh_voices(), n, sample_rate, wavetable)
    second = render_audio(_fresh_voices(), n, sample_rate, wavetable)
    identical = len(first) == len(second) and all(
        a == b for a, b in zip(first, second)
    )
    return {
        "deterministic": identical,
        "max_abs_diff": max((abs(a - b) for a, b in zip(first, second)),
                            default=0.0),
        "num_samples": len(first),
    }


# ---------------------------------------------------------------------------
# 自检：把六个缺陷的修复场景各跑一遍
# ---------------------------------------------------------------------------

def _self_check() -> None:
    # 1. 按采样率索引：96k 的增量恰为 48k 的一半，周期数不变
    inc48 = index_by_rate(48000, 440.0, BASE_TABLE_LEN)
    inc96 = index_by_rate(96000, 440.0, BASE_TABLE_LEN)
    assert abs(inc96 - inc48 / 2.0) < 1e-9
    cycles48 = inc48 / BASE_TABLE_LEN * 48000
    cycles96 = inc96 / BASE_TABLE_LEN * 96000
    assert abs(cycles48 - cycles96) < 1e-9 and abs(cycles48 - 440.0) < 1e-9
    print("[1/6] index_by_rate        PASS  48k/96k 每秒周期数均为 440Hz")

    # 2. 每音符独立状态：两个音符各自推进，互不覆盖相位
    saw = Wavetable.generate(SAW)
    v1 = per_note_state(60, 100, 48000, table=saw)
    v2 = per_note_state(67, 100, 48000, table=saw)
    p1_before, p2_before = v1["phase"], v2["phase"]
    v2["phase"] = _fract(v2["phase"] + v2["increment"] / BASE_TABLE_LEN)
    assert v1["phase"] == p1_before and v1["phase"] != v2["phase"]
    assert v2["phase"] != p2_before
    print("[2/6] per_note_state       PASS  和弦音符相位互不覆盖")

    # 3. 包络按样本推进：短于一个 128 块的音符也能走完 attack
    state = per_note_state(72, 100, 48000, table=saw)
    state["envelope"] = {"attack": 0.001, "decay": 0.01,
                         "sustain": 0.5, "release": 0.005}
    levels = [envelope_per_sample(state) for _ in range(64)]
    assert levels[0] > 0.0 and max(levels) >= 0.999
    assert all(abs(levels[i] - levels[i - 1]) < 0.5 for i in range(1, len(levels)))
    print("[3/6] envelope_per_sample  PASS  64 样本内 attack 平滑到顶，无块跳变")

    # 4. 原子切换：旧槽位不变，新槽位版本号递增，对象不可变
    sine = Wavetable.generate(SINE)
    slot0 = TableSlot(saw)
    slot1 = atomic_table_swap(slot0, sine)
    assert slot0.table is saw and slot1.table is sine
    assert slot1.version == slot0.version + 1
    try:
        slot0.table = sine  # type: ignore[misc]
        raise AssertionError("槽位应当不可变")
    except AttributeError:
        pass
    print("[4/6] atomic_table_swap    PASS  旧槽位完整保留，新槽位原子发布")

    # 5. 按基频选 mip：高音选深层、低音选浅层
    mip_low = mip_by_f0(20.0, 48000, saw.num_mips)
    mip_mid = mip_by_f0(55.0, 48000, saw.num_mips)
    mip_high = mip_by_f0(8000.0, 48000, saw.num_mips)
    assert mip_low == 0 and mip_low < mip_mid < mip_high
    print(f"[5/6] mip_by_f0            PASS  20Hz->层{mip_low} "
          f"55Hz->层{mip_mid} 8kHz->层{mip_high}")

    # 6. 释放尾巴补齐：note_off 后报告的剩余样本恰好走完 release
    voice = per_note_state(60, 100, 48000, table=saw)
    voice["envelope"] = {"attack": 0.001, "decay": 0.01,
                         "sustain": 0.5, "release": 0.02}
    for _ in range(480):
        envelope_per_sample(voice)
    note_off(voice)
    tail = release_tail_fill([voice], 48000)
    assert tail["pad_samples"] > 0 and not tail["finished"]
    for _ in range(tail["pad_samples"]):
        if voice["alive"]:
            envelope_per_sample(voice)
    assert not voice["alive"] and voice["env_level"] == 0.0
    assert release_tail_fill([voice], 48000)["finished"]
    print(f"[6/6] release_tail_fill    PASS  补齐 {tail['pad_samples']} "
          "样本后包络归零")

    # 端到端：渲染 + 呈现 + 校验 + 审计 + 确定性
    audio = render_audio([per_note_state(60, 100, 48000, table=saw)],
                         1024, 48000)
    assert validate_render(audio, 48000)["ok"]
    audit = audit_audio(audio, 48000)
    assert audit["clicks"] == 0 and not audit["silent"]
    presented = present_audio(audio, 48000)
    assert len(presented["pcm"]) == 1024
    det = determinism_audio(None, 1024, 48000, saw)
    assert det["deterministic"]
    print("end-to-end                PASS  渲染/呈现/校验/审计/确定性全部通过")


if __name__ == "__main__":
    _self_check()
