import argparse
import sys
import threading
import queue

import aria.sdk as aria
import cv2
import numpy as np
from common import quit_keypress, update_iptables
import whisper
"""
1:接收麦克风数据
2:语音识别(Whisper)
----------------------------
线程1: Aria 音频回调线程,reshape(N,7),用一个干净通道,Aria给的音频是：整型 PCM,whisper要的是float32,大致在 [-1, 1]
把音频交给队列
第二个线程（audio_worker）是：
专门负责“听音频、判断一句话什么时候结束、然后把整句话交给 Whisper”的人
"""

def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。

    --update_iptables:
        Linux 下可选更新 iptables 规则，以便能接收 Aria 设备的数据流。
        action="store_true" 表示：命令行出现该 flag,则值为 True,否则为 False。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--update_iptables",
        default=False,
        action="store_true",
        help="Update iptables to enable receiving the data stream, only for Linux.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    # 仅在 Linux 且用户明确要求时更新 iptables
    if args.update_iptables and sys.platform.startswith("linux"):
        update_iptables()

    # 设置 Aria SDK 的日志级别（Info：一般信息；Debug 会更详细）
    aria.set_log_level(aria.Level.Info)

    print("Loading Whisper model...")
    model = whisper.load_model("tiny")

    # ====== 新增：队列 & 运行标志 ======
    audio_queue = queue.Queue(maxsize=100)
    running = True

    # 1. Create StreamingClient instance
    streaming_client = aria.StreamingClient()

    # 2. Configure subscription to AUDIO only
    config = streaming_client.subscription_config
    config.subscriber_data_type = aria.StreamingDataType.Audio
    config.message_queue_size[aria.StreamingDataType.Audio] = 10

    options = aria.StreamingSecurityOptions()
    options.use_ephemeral_certs = True
    config.security_options = options
    streaming_client.subscription_config = config

    #重采样函数：48kHz -> 16kHz
    def resample_48k_to_16k(x: np.ndarray) -> np.ndarray:
        """
        将 48kHz 单声道 float PCM 重采样到 16kHz。

        Whisper 通常期望输入为 16kHz 单声道音频。
        这里用 np.interp 做线性插值重采样（实现简单，语音识别一般够用）。

        参数:
            x: shape (N,), float32，采样率 48000Hz

        返回:
            y: shape (M,), float32，采样率 16000Hz
        """
        import numpy as np
        old_sr = 48000
        new_sr = 16000
        if len(x) == 0:
            return x.astype(np.float32)

        duration = len(x) / old_sr
        new_len = int(duration * new_sr)

        old_t = np.linspace(0, duration, len(x), endpoint=False)
        new_t = np.linspace(0, duration, new_len, endpoint=False)

        y = np.interp(new_t, old_t, x).astype(np.float32)
        return y

    

    # 3. Create observer
    class StreamingClientObserver:
        def __init__(self):
            # 回调里不再做 buffer，只负责把 chunk 丢到队列
            self.FULL_SCALE = 4505344.0

        def on_audio_received(self, audio, record):
            # 转 numpy
            arr = np.array(audio.data, dtype=np.int32).reshape(-1, 7)
            mic1_raw = arr[:, 1].astype(np.float32)
            mic0 = mic1_raw / self.FULL_SCALE

            # 尝试丢到队列，队列满就丢弃这个 chunk（避免阻塞）
            try:
                audio_queue.put_nowait(mic0)
            except queue.Full:
                # 如果你想 debug，可以在这里 print 一下
                pass

    observer = StreamingClientObserver()
    streaming_client.set_streaming_client_observer(observer)

    # ====== 后台线程：做 VAD + Whisper ======
    def audio_worker():
        samplerate = 48000
        buffer = np.zeros(0, dtype=np.float32)

        # VAD 参数（可以之后慢慢调）
        energy_thresh = 0.004      # 能量阈值（越小越敏感）
        min_speech_len = int(0.5 * samplerate)   # 至少 0.8 秒才算一句
        max_utter_len = int(10 * samplerate)     # 最多一句 10 秒，防止太长
        silence_needed = int(0.4 * samplerate)   # 连续 0.5 秒低于阈值 = 结束
        in_speech = False
        silence_count = 0

        nonlocal running

        while running:
            try:
                chunk = audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # 拼接到 buffer
            buffer = np.concatenate([buffer, chunk])

            # 最近 0.2 秒用来算能量
            win = int(0.2 * samplerate)
            recent = buffer[-win:] if len(buffer) >= win else buffer
            if len(recent) == 0:
                continue
            rms = np.sqrt(np.mean(recent**2))

            # 简单 VAD 状态机
            if not in_speech:
                # 从静音进入「可能在说话」
                if rms > energy_thresh:
                    in_speech = True
                    silence_count = 0
            else:
                # 已经在说话
                if rms < energy_thresh:
                    silence_count += len(chunk)
                else:
                    silence_count = 0

            # 结束条件：足够静音 或 太长
            if in_speech and (silence_count > silence_needed or len(buffer) > max_utter_len):
                if len(buffer) > min_speech_len:
                    segment_48k = buffer.copy()

                    # ✅ 重采样到 16k
                    segment_16k = resample_48k_to_16k(segment_48k)

                    try:
                        # 这里就是真正给 Whisper 的 16k PCM
                        result = model.transcribe(segment_16k, fp16=False, language="en")
                        text = result["text"].strip()
                        if text:
                            print("Whisper result:", text, "\n")
                    except Exception as e:
                        print("Whisper 出错：", e)


                # 重置状态
                buffer = np.zeros(0, dtype=np.float32)
                in_speech = False
                silence_count = 0

    worker_thread = threading.Thread(target=audio_worker, daemon=True)
    worker_thread.start()

    # 4. Subscribe
    print("Start listening to AUDIO stream…")
    streaming_client.subscribe()

    # 5. Main loop
    try:
        while not quit_keypress():
            pass
    except KeyboardInterrupt:
        print("KeyboardInterrupt, exiting...")
    finally:
        print("Stopping…")
        # 通知后台线程退出
        running = False
        streaming_client.unsubscribe()
        # 等线程结束（daemon=True 时这一步可以省，但更干净）
        worker_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
