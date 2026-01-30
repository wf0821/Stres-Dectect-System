# from cgitb import small
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Callable
import os
import io
import base64
import json
import textwrap
import queue
import sqlite3
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image, ImageTk
from PIL import ImageDraw, ImageFont
import shutil

try:
    import winsound  # Windows alarm
except Exception:
    winsound = None

try:
    from ultralytics import YOLO
except Exception as exc:
    YOLO = None
    _import_error = exc
else:
    _import_error = None

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import tkinter.font as tkfont

# 数据可视化库
try:
    import matplotlib

    matplotlib.use('TkAgg')  # 使用TkAgg后端
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import matplotlib.pyplot as plt

    # 设置matplotlib中文字体
    try:
        # 尝试设置中文字体
        font_list = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi', 'FangSong']
        for font_name in font_list:
            try:
                plt.rcParams['font.sans-serif'] = [font_name]
                plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
                # 测试字体是否可用
                fig_test = plt.figure(figsize=(1, 1))
                ax_test = fig_test.add_subplot(111)
                ax_test.text(0.5, 0.5, '测试', fontsize=10)
                plt.close(fig_test)
                print(f"[调试] matplotlib中文字体设置为: {font_name}")
                break
            except Exception:
                continue
        else:
            # 如果所有字体都不可用，尝试使用系统字体路径
            try:
                fonts_dir = os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts')
                font_paths = [
                    os.path.join(fonts_dir, 'simhei.ttf'),
                    os.path.join(fonts_dir, 'msyh.ttf'),
                    os.path.join(fonts_dir, 'simsun.ttc'),
                ]
                for font_path in font_paths:
                    if os.path.exists(font_path):
                        from matplotlib.font_manager import FontProperties

                        prop = FontProperties(fname=font_path)
                        plt.rcParams['font.family'] = prop.get_name()
                        plt.rcParams['axes.unicode_minus'] = False
                        print(f"[调试] matplotlib中文字体从文件加载: {font_path}")
                        break
            except Exception as e:
                print(f"[警告] matplotlib中文字体设置失败: {e}")
    except Exception as e:
        print(f"[警告] matplotlib中文字体配置异常: {e}")
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("[警告] matplotlib未安装，可视化功能不可用")

# Excel导出库
try:
    import pandas as pd

    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("[警告] pandas未安装，Excel导出功能不可用")

# 语音识别和合成库
try:
    import speech_recognition as sr

    SR_AVAILABLE = True
except ImportError:
    SR_AVAILABLE = False

# Windows 平台：设置选择器事件循环以避免关闭时 "Event loop is closed" 警告
try:
    if os.name == 'nt':
        import asyncio as _asyncio_win

        try:
            _asyncio_win.set_event_loop_policy(_asyncio_win.WindowsSelectorEventLoopPolicy())
        except Exception:
            pass
except Exception:
    pass

# 主流TTS：edge-tts（微软在线神经语音）+ playsound 播放
try:
    import asyncio
    import tempfile
    import edge_tts  # pip install edge-tts

    try:
        from playsound import playsound as _playsound  # pip install playsound

        _playsound_available = True
    except Exception:
        _playsound_available = False
    TTS_AVAILABLE = True
except Exception:
    edge_tts = None
    _playsound_available = False
    TTS_AVAILABLE = False


def _iou(box_a: List[int], box_b: List[int]) -> float:
    """计算两个边界框的IoU"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class SimpleTracker:
    """简单的人脸跟踪器"""

    def __init__(self, max_age: int = 30, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.next_id = 1
        self.tracks: Dict[int, Dict] = {}

    def update(self, detections: List[Dict]) -> List[Dict]:
        # 增加年龄
        for tr in self.tracks.values():
            tr["age"] += 1

        assigned_dets = set()
        # 匹配现有跟踪
        for tid, tr in list(self.tracks.items()):
            best_iou = 0.0
            best_idx = -1
            for idx, det in enumerate(detections):
                if idx in assigned_dets:
                    continue
                i = _iou(tr["box"], det["box"])
                if i > best_iou:
                    best_iou = i
                    best_idx = idx
            if best_iou >= self.iou_threshold and best_idx >= 0:
                det = detections[best_idx]
                tr["box"] = det["box"]
                tr["conf"] = det.get("conf", 0.0)
                tr["age"] = 0
                assigned_dets.add(best_idx)

        # 为未匹配的检测创建跟踪
        for idx, det in enumerate(detections):
            if idx in assigned_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"id": tid, "box": det["box"], "conf": det.get("conf", 0.0), "age": 0}

        # 移除过期跟踪
        for tid in list(self.tracks.keys()):
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        return list(self.tracks.values())


class ConditionRecorder:
    """状态数据记录器 - 使用SQLite数据库"""

    def __init__(self, db_path: str = "condition_history.db"):
        self.db_path = db_path
        self._init_database()

    def _init_database(self):
        """初始化数据库表"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS condition_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    condition TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source TEXT,
                    face_count INTEGER DEFAULT 1,
                    notes TEXT
                )
            """)
            # 创建索引以提高查询速度
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON condition_records(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_condition ON condition_records(condition)")
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[错误] 数据库初始化失败: {e}")

    def record_condition(self, condition: str, confidence: float, source: str = "camera",
                         face_count: int = 1, notes: str = None):
        """记录一次状态检测"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cursor.execute("""
                INSERT INTO condition_records (timestamp, condition, confidence, source, face_count, notes)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (timestamp, condition, confidence, source, face_count, notes))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"[错误] 记录状态失败: {e}")
            return False

    def get_condition_statistics(self, start_date: str = None, end_date: str = None) -> Dict:
        """获取状态统计信息"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            query = "SELECT condition, COUNT(*) as count, AVG(confidence) as avg_conf FROM condition_records"
            conditions = []
            params = []

            if start_date:
                conditions.append("timestamp >= ?")
                params.append(start_date)
            if end_date:
                conditions.append("timestamp <= ?")
                params.append(end_date)

            if conditions:
                query += " WHERE " + " AND ".join(conditions)

            query += " GROUP BY condition ORDER BY count DESC"

            cursor.execute(query, params)
            results = cursor.fetchall()

            stats = {
                "condition_counts": {},
                "condition_avg_conf": {},
                "total_records": 0
            }

            for condition, count, avg_conf in results:
                stats["condition_counts"][condition] = count
                stats["condition_avg_conf"][condition] = avg_conf if avg_conf else 0.0
                stats["total_records"] += count

            conn.close()
            return stats
        except Exception as e:
            print(f"[错误] 获取统计信息失败: {e}")
            return {"condition_counts": {}, "condition_avg_conf": {}, "total_records": 0}

    def get_condition_timeline(self, start_date: str = None, end_date: str = None,
                               group_by: str = "hour") -> List[Tuple]:
        """获取状态时间线数据
        group_by: 'hour', 'day', 'week'
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            if group_by == "hour":
                time_format = "strftime('%Y-%m-%d %H:00:00', timestamp)"
            elif group_by == "day":
                time_format = "date(timestamp)"
            elif group_by == "week":
                time_format = "strftime('%Y-W%W', timestamp)"
            else:
                time_format = "date(timestamp)"

            query = f"""
                SELECT {time_format} as time_group, condition, COUNT(*) as count
                FROM condition_records
            """
            conditions = []
            params = []

            if start_date:
                conditions.append("timestamp >= ?")
                params.append(start_date)
            if end_date:
                conditions.append("timestamp <= ?")
                params.append(end_date)

            if conditions:
                query += " WHERE " + " AND ".join(conditions)

            query += " GROUP BY time_group, condition ORDER BY time_group"

            cursor.execute(query, params)
            results = cursor.fetchall()
            conn.close()
            return results
        except Exception as e:
            print(f"[错误] 获取时间线失败: {e}")
            return []

    def get_all_records(self, start_date: str = None, end_date: str = None,
                        limit: int = None) -> List[Dict]:
        """获取所有记录"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            query = "SELECT id, timestamp, condition, confidence, source, face_count, notes FROM condition_records"
            conditions = []
            params = []

            if start_date:
                conditions.append("timestamp >= ?")
                params.append(start_date)
            if end_date:
                conditions.append("timestamp <= ?")
                params.append(end_date)

            if conditions:
                query += " WHERE " + " AND ".join(conditions)

            query += " ORDER BY timestamp DESC"

            if limit:
                query += f" LIMIT {limit}"

            cursor.execute(query, params)
            results = cursor.fetchall()
            conn.close()

            records = []
            for row in results:
                records.append({
                    "id": row[0],
                    "timestamp": row[1],
                    "condition": row[2],
                    "confidence": row[3],
                    "source": row[4],
                    "face_count": row[5],
                    "notes": row[6]
                })
            return records
        except Exception as e:
            print(f"[错误] 获取记录失败: {e}")
            return []

    def export_to_csv(self, filepath: str, start_date: str = None, end_date: str = None):
        """导出为CSV文件"""
        try:
            records = self.get_all_records(start_date, end_date)
            if not records:
                return False

            import csv
            with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=["id", "timestamp", "condition", "confidence",
                                                       "source", "face_count", "notes"])
                writer.writeheader()
                writer.writerows(records)
            return True
        except Exception as e:
            print(f"[错误] CSV导出失败: {e}")
            return False

    def export_to_json(self, filepath: str, start_date: str = None, end_date: str = None):
        """导出为JSON文件"""
        try:
            records = self.get_all_records(start_date, end_date)
            if not records:
                return False

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            print(f"[错误] JSON导出失败: {e}")
            return False

    def export_to_excel(self, filepath: str, start_date: str = None, end_date: str = None):
        """导出为Excel文件"""
        if not PANDAS_AVAILABLE:
            return False
        try:
            records = self.get_all_records(start_date, end_date)
            if not records:
                return False

            df = pd.DataFrame(records)
            df.to_excel(filepath, index=False, engine='openpyxl')
            return True
        except Exception as e:
            print(f"[错误] Excel导出失败: {e}")
            return False

    def clear_all_records(self) -> bool:
        """清空所有状态记录"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM condition_records")
            conn.commit()
            conn.close()
            print("[调试] 已清空 condition_records 表中的所有记录")
            return True
        except Exception as e:
            print(f"[错误] 清空状态记录失败: {e}")
            return False


class ConditionVisualizer:
    """状态数据可视化窗口"""

    def __init__(self, parent, recorder: ConditionRecorder):
        self.parent = parent
        self.recorder = recorder
        self.window = tk.Toplevel(parent)
        self.window.title("状态统计可视化")
        self.window.geometry("1000x700")

        # 创建Notebook用于多标签页
        notebook = ttk.Notebook(self.window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 状态分布图
        self.dist_frame = ttk.Frame(notebook)
        notebook.add(self.dist_frame, text="状态分布")
        self._create_distribution_chart()

        # 统计信息
        self.stats_frame = ttk.Frame(notebook)
        notebook.add(self.stats_frame, text="统计信息")
        self._create_statistics_view()

    def _create_distribution_chart(self):
        """创建状态分布饼图和柱状图"""
        if not MATPLOTLIB_AVAILABLE:
            ttk.Label(self.dist_frame, text="matplotlib未安装，无法显示图表").pack(pady=20)
            return

        stats = self.recorder.get_condition_statistics()

        # 创建图表
        fig = Figure(figsize=(10, 6), dpi=100)

        # 确保使用中文字体
        try:
            from matplotlib.font_manager import FontProperties
            fonts_dir = os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts')
            font_paths = [
                os.path.join(fonts_dir, 'simhei.ttf'),
                os.path.join(fonts_dir, 'msyh.ttf'),
                os.path.join(fonts_dir, 'simsun.ttc'),
            ]
            cn_font = None
            for font_path in font_paths:
                if os.path.exists(font_path):
                    try:
                        cn_font = FontProperties(fname=font_path)
                        break
                    except Exception:
                        continue
            if cn_font is None:
                # 使用系统默认中文字体名称
                cn_font = FontProperties(family='SimHei')
        except Exception:
            cn_font = None

        # 饼图
        ax1 = fig.add_subplot(121)
        if stats["condition_counts"]:
            conditions = list(stats["condition_counts"].keys())
            counts = list(stats["condition_counts"].values())
            colors = plt.cm.Set3(range(len(conditions)))
            # 调整文字位置：pctdistance控制百分比文字距离，labeldistance控制标签距离
            ax1.pie(counts, labels=conditions, autopct='%1.1f%%', colors=colors, startangle=90,
                    pctdistance=0.85, labeldistance=1.05,
                    textprops={'fontproperties': cn_font} if cn_font else {})
            ax1.set_title("状态分布（饼图）", fontproperties=cn_font if cn_font else None)
        else:
            ax1.text(0.5, 0.5, "暂无数据", ha='center', va='center', transform=ax1.transAxes,
                     fontproperties=cn_font if cn_font else None)
            ax1.set_title("状态分布（饼图）", fontproperties=cn_font if cn_font else None)

        # 柱状图
        ax2 = fig.add_subplot(122)
        if stats["condition_counts"]:
            conditions = list(stats["condition_counts"].keys())
            counts = list(stats["condition_counts"].values())
            bars = ax2.bar(conditions, counts, color=colors)
            ax2.set_title("状态分布（柱状图）", fontproperties=cn_font if cn_font else None)
            ax2.set_xlabel("状态类型", fontproperties=cn_font if cn_font else None)
            ax2.set_ylabel("检测次数", fontproperties=cn_font if cn_font else None)
            ax2.tick_params(axis='x', rotation=45)
            # 设置x轴标签字体
            if cn_font:
                for label in ax2.get_xticklabels():
                    label.set_fontproperties(cn_font)
            # 添加数值标签
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2., height,
                         f'{int(height)}', ha='center', va='bottom')
        else:
            ax2.text(0.5, 0.5, "暂无数据", ha='center', va='center', transform=ax2.transAxes,
                     fontproperties=cn_font if cn_font else None)
            ax2.set_title("状态分布（柱状图）", fontproperties=cn_font if cn_font else None)

        canvas = FigureCanvasTkAgg(fig, self.dist_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _create_statistics_view(self):
        """创建统计信息视图"""
        stats = self.recorder.get_condition_statistics()

        # 创建滚动文本框
        text_frame = ttk.Frame(self.stats_frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        text_widget = tk.Text(text_frame, wrap=tk.WORD, font=("Arial", 11))
        scrollbar = ttk.Scrollbar(text_frame, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)

        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 写入统计信息
        text_widget.insert(tk.END, "=" * 50 + "\n")
        text_widget.insert(tk.END, "状态统计信息\n")
        text_widget.insert(tk.END, "=" * 50 + "\n\n")

        text_widget.insert(tk.END, f"总记录数: {stats['total_records']}\n\n")

        text_widget.insert(tk.END, "各状态检测次数:\n")
        text_widget.insert(tk.END, "-" * 50 + "\n")
        for condition, count in sorted(stats["condition_counts"].items(), key=lambda x: x[1], reverse=True):
            avg_conf = stats["condition_avg_conf"].get(condition, 0.0)
            text_widget.insert(tk.END, f"  {condition:8s}: {count:4d} 次 (平均置信度: {avg_conf:.2f})\n")

        text_widget.insert(tk.END, "\n")
        text_widget.insert(tk.END, "=" * 50 + "\n")

        text_widget.config(state=tk.DISABLED)


class ConditionTalkingWindow:
    """状态对话语音对话窗口"""

    def __init__(self, parent_app, detected_condition: str, face_image: np.ndarray):
        self.parent_app = parent_app
        self.detected_condition = detected_condition
        self.face_image = face_image
        self.closed = False

        self.root = tk.Toplevel(parent_app.root)
        self.root.title("语音对话界面")
        self.root.geometry("800x600")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # 语音识别和合成状态
        self.is_listening = False
        self.is_speaking = False
        self.conversation_history = []  # 对话历史
        self.last_speech_time = 0  # 上次检测到语音的时间
        self.silence_threshold = 2.0  # 静音阈值（秒）
        self.whisper_model = None  # Whisper模型缓存
        self.tts_start_time = 0  # TTS开始时间

        # Whisper优化配置
        self.whisper_initialized = False
        self.whisper_loading = False
        self.audio_energy_threshold = 500  # 音频能量阈值
        self.min_audio_duration = 0.5  # 最小音频时长（秒）
        self.max_audio_duration = 8.0  # 最大音频时长（秒）
        self.recognition_timeout = 10  # 识别超时时间（秒）
        self._tts_play_obj = None  # simpleaudio PlayObject

        # 异步识别状态
        self.recognition_in_progress = False
        self.recognition_queue = queue.Queue()
        self.recognition_worker = None
        self.user_stopped = False  # 用户主动停止标志

        # 显示检测到的状态
        condition_frame = ttk.LabelFrame(self.root, text="检测到的状态")
        condition_frame.pack(fill=tk.X, padx=10, pady=5)
        ttk.Label(condition_frame, text=f"状态: {detected_condition}", font=("Arial", 12, "bold")).pack(pady=5)

        # 对话显示区域
        chat_frame = ttk.LabelFrame(self.root, text="对话内容")
        chat_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.chat_text = tk.Text(chat_frame, wrap=tk.WORD, height=20, state=tk.DISABLED)
        scrollbar = ttk.Scrollbar(chat_frame, command=self.chat_text.yview)
        self.chat_text.configure(yscrollcommand=scrollbar.set)

        self.chat_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 控制按钮
        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(fill=tk.X, padx=10, pady=5)

        # 按钮颜色样式定义
        try:
            style = ttk.Style()
            style.configure("Green.TButton", background="#4CAF50", foreground="black")
            style.configure("Blue.TButton", background="#2196F3", foreground="black")
            style.configure("Red.TButton", background="#F44336", foreground="black")
            style.configure("Orange.TButton", background="#FF9800", foreground="black")
            style.configure("Purple.TButton", background="#9C27B0", foreground="black")
            style.configure("Teal.TButton", background="#009688", foreground="black")
            style.configure("Gray.TButton", background="#9E9E9E", foreground="black")
            style.configure("Yellow.TButton", background="#FFEB3B", foreground="black")
            style.configure("DarkBlue.TButton", background="#3F51B5", foreground="black")
            style.configure("Pink.TButton", background="#E91E63", foreground="black")
        except Exception:
            pass

        self.listen_btn = ttk.Button(btn_frame, text="开始对话", command=self.start_conversation, style="Green.TButton")
        self.listen_btn.pack(side=tk.LEFT, padx=5)

        self.stop_btn = ttk.Button(btn_frame, text="停止对话", command=self.stop_conversation, state=tk.DISABLED,
                                   style="Red.TButton")
        self.stop_btn.pack(side=tk.LEFT, padx=5)

        self.manual_btn = ttk.Button(btn_frame, text="手动输入", command=self.open_manual_input, style="Blue.TButton")
        self.manual_btn.pack(side=tk.LEFT, padx=5)

        ttk.Button(btn_frame, text="关闭", command=self.on_close, style="DarkBlue.TButton").pack(side=tk.RIGHT, padx=5)

        # 状态显示
        self.status_var = tk.StringVar(value="就绪")
        status_label = ttk.Label(self.root, textvariable=self.status_var)
        status_label.pack(pady=5)

        # 自动开始对话
        self.root.after(500, self.auto_start_conversation)

    def _get_condition_greeting(self) -> str:
        if self.detected_condition == "应激":
            return "我是牛爷爷，牛场智能检测AI，检测到这头牛可能处于应激状态，我可以给出一些建议，请说出你的问题吧"
        elif self.detected_condition == "助手模式":
            return "您好，我是牛场智能助手，拥有丰富的养牛经验，您可以问我关于牛场管理、健康或饲养的任何问题哦~"
        return "当前牛只状态平稳，如有需要可以随时查看。"

    def auto_start_conversation(self):
        """自动开始第一轮对话"""
        greeting_message = self._get_condition_greeting()
        self.add_message("牛爷爷", greeting_message)
        self.speak(greeting_message)
        self._preload_whisper_model()
        self._start_recognition_worker()

    def add_message(self, speaker: str, message: str):
        """添加对话消息到显示区域"""
        try:
            if not self.root.winfo_exists():
                return
            self.chat_text.config(state=tk.NORMAL)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.chat_text.insert(tk.END, f"[{timestamp}] {speaker}: {message}\n\n")
            self.chat_text.see(tk.END)
            self.chat_text.config(state=tk.DISABLED)
        except tk.TclError:
            pass
        except Exception as e:
            print(f"[错误] 添加消息失败: {e}")

    def speak(self, text: str):
        """TTS语音播报"""
        if not TTS_AVAILABLE or edge_tts is None:
            self.add_message("系统", f"[TTS不可用] {text}")
            return

        self.is_speaking = True
        self.tts_start_time = time.time()
        self.status_var.set("正在播报...")

        def _speak_worker():
            tmp_path = None
            mp3_path = None
            try:
                if self.closed:
                    return
                voice_name = os.getenv("EDGE_TTS_VOICE", "zh-CN-XiaoxiaoNeural")
                rate = os.getenv("EDGE_TTS_RATE", "+0%")
                volume = os.getenv("EDGE_TTS_VOLUME", "+0%")

                async def _synthesize():
                    nonlocal mp3_path
                    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fmp3:
                        mp3_path = fmp3.name
                    communicate = edge_tts.Communicate(text, voice=voice_name, rate=rate, volume=volume)
                    await communicate.save(mp3_path)

                try:
                    asyncio.run(_synthesize())
                except RuntimeError:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(_synthesize())
                    loop.close()

                played = False
                if _playsound_available and (mp3_path is not None) and (not self.closed):
                    try:
                        # 使用阻塞播放（playsound的block=True是必需的）
                        # 但播放是在独立线程中，不会阻塞主线程
                        _playsound(mp3_path, block=True)
                        played = True
                    except Exception as _e:
                        print(f"[调试] playsound 播放失败: {_e}")

                if not self.closed and not getattr(self, 'user_stopped', False):
                    try:
                        self.root.after(0, lambda: setattr(self, 'is_speaking', False))
                        self.root.after(0, lambda: self.status_var.set("就绪"))
                        print("[调试] TTS播报完成，恢复监听...")
                        self.root.after(150, self.force_restart_listening)
                    except tk.TclError:
                        pass
            except Exception as e:
                if not self.closed:
                    try:
                        self.root.after(0, lambda: self.add_message("系统", f"TTS错误: {e}"))
                        self.root.after(0, lambda: setattr(self, 'is_speaking', False))
                    except tk.TclError:
                        pass
            finally:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
                if mp3_path:
                    try:
                        os.unlink(mp3_path)
                    except Exception:
                        pass

        threading.Thread(target=_speak_worker, daemon=True).start()

    def _preload_whisper_model(self):
        """预加载Whisper模型"""
        if self.whisper_initialized or self.whisper_loading:
            return

        def _load_worker():
            try:
                self.whisper_loading = True
                print("[调试] 预加载Whisper模型...")
                import whisper
                self.whisper_model = whisper.load_model("small")
                self.whisper_initialized = True
                print("[调试] Whisper模型预加载完成")
            except Exception as e:
                print(f"[错误] Whisper模型预加载失败: {e}")
                self.whisper_loading = False

        threading.Thread(target=_load_worker, daemon=True).start()

    def _start_recognition_worker(self):
        """启动异步识别工作线程"""
        if self.recognition_worker is not None:
            return

        def _recognition_worker():
            while True:
                try:
                    audio_data = self.recognition_queue.get(timeout=1.0)
                    if audio_data is None:
                        break
                    audio, callback = audio_data
                    text = self._recognize_with_whisper(audio)
                    if callback:
                        try:
                            callback(text)
                        except Exception as e:
                            print(f"[错误] 识别回调失败: {e}")
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"[错误] 识别工作线程异常: {e}")

        self.recognition_worker = threading.Thread(target=_recognition_worker, daemon=True)
        self.recognition_worker.start()

    def _is_valid_audio(self, audio_data: bytes) -> bool:
        """检查音频是否有效"""
        try:
            import numpy as np
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            if len(audio_array) < 8000:
                return False
            energy = np.sum(audio_array.astype(np.float32) ** 2) / max(1, len(audio_array))
            if energy < self.audio_energy_threshold:
                return False
            if np.all(audio_array == 0):
                return False
            return True
        except Exception as e:
            print(f"[调试] 音频验证失败: {e}")
            return False

    def _is_noise_or_advertisement(self, text: str) -> bool:
        """判断是否为噪音或广告语"""
        if not text:
            return True
        import re
        text_lower = text.lower().strip()
        ad_patterns = [
            r'请不吝.*?点赞', r'订阅.*?转发', r'打赏.*?支持',
            r'点赞.*?订阅.*?转发', r'打赏.*?打赏.*?打赏',
            r'感谢.*?观看', r'欢迎.*?关注', r'记得.*?点赞.*?订阅',
            r'一键三连', r'投币.*?收藏',
        ]
        for pattern in ad_patterns:
            if re.search(pattern, text_lower):
                return True
        words = re.findall(r'\S+', text)
        if len(words) > 0:
            unique_words = set(words)
            if len(unique_words) < len(words) * 0.5 and len(words) > 3:
                from collections import Counter
                word_counts = Counter(words)
                if any(count >= 3 for count in word_counts.values()):
                    return True
        return False

    def _clean_whisper_text(self, text: str) -> str:
        """清理Whisper识别结果"""
        if not text:
            return ""
        text = text.strip()
        if self._is_noise_or_advertisement(text):
            print(f"[调试] 过滤噪音/广告语: {text}")
            return ""
        import re
        text = re.sub(r'[。，！？]{2,}', lambda m: m.group(0)[0], text)
        if len(text) < 2:
            return ""
        if re.match(r'^[，。！？\s]+$', text):
            return ""
        return text

    def _recognize_with_whisper(self, audio) -> str:
        """使用Whisper进行语音识别（优化版）"""
        try:
            if not self.whisper_initialized:
                print("[调试] Whisper模型未初始化，跳过识别")
                return ""

            # 检查音频数据
            audio_data = audio.get_wav_data()
            if not self._is_valid_audio(audio_data):
                print("[调试] 音频数据无效，跳过Whisper识别")
                return ""

            # 将WAV数据转换为numpy数组，避免依赖ffmpeg
            import wave
            import io
            import numpy as np

            result = None

            # 方法1: 尝试使用numpy数组直接传递（避免ffmpeg依赖）
            try:
                # 使用io.BytesIO将字节数据转换为文件对象
                wav_io = io.BytesIO(audio_data)
                with wave.open(wav_io, 'rb') as wav_file:
                    # 获取音频参数
                    sample_rate = wav_file.getframerate()
                    n_channels = wav_file.getnchannels()
                    sample_width = wav_file.getsampwidth()
                    n_frames = wav_file.getnframes()

                    # 读取音频数据
                    frames = wav_file.readframes(n_frames)

                    # 根据采样宽度转换为numpy数组
                    if sample_width == 1:
                        dtype = np.uint8
                        audio_array = np.frombuffer(frames, dtype=dtype).astype(np.float32) / 128.0 - 1.0
                    elif sample_width == 2:
                        dtype = np.int16
                        audio_array = np.frombuffer(frames, dtype=dtype).astype(np.float32) / 32768.0
                    elif sample_width == 4:
                        dtype = np.int32
                        audio_array = np.frombuffer(frames, dtype=dtype).astype(np.float32) / 2147483648.0
                    else:
                        raise ValueError(f"不支持的采样宽度: {sample_width}")

                    # 如果是立体声，转换为单声道（取平均值）
                    if n_channels == 2:
                        audio_array = audio_array.reshape(-1, 2).mean(axis=1)
                    elif n_channels > 2:
                        audio_array = audio_array.reshape(-1, n_channels).mean(axis=1)

                    # 确保音频数据在[-1, 1]范围内，并强制转换为float32
                    audio_array = np.clip(audio_array, -1.0, 1.0).astype(np.float32)

                    # 如果采样率不是16000Hz，需要重采样（Whisper要求16000Hz）
                    if sample_rate != 16000:
                        # 使用numpy的线性插值重采样（不依赖scipy）
                        original_length = len(audio_array)
                        num_samples = int(original_length * 16000.0 / float(sample_rate))
                        if num_samples > 0 and num_samples != original_length:
                            # 创建新的采样点位置
                            x_old = np.arange(original_length, dtype=np.float64)
                            x_new = np.linspace(0, original_length - 1, num_samples, dtype=np.float64)
                            # 执行线性插值
                            audio_array = np.interp(x_new, x_old, audio_array.astype(np.float64)).astype(np.float32)
                            print(
                                f"[调试] 音频重采样: {sample_rate}Hz -> 16000Hz ({original_length} -> {len(audio_array)} samples)")
                        else:
                            if num_samples == original_length:
                                print(f"[调试] 采样率接近，无需重采样: {sample_rate}Hz")
                            else:
                                print(f"[警告] 重采样后样本数为0，跳过重采样")

                    # 确保最终数组是float32类型、一维数组（Whisper要求）
                    audio_array = np.ascontiguousarray(audio_array, dtype=np.float32).flatten()

                    # 验证数组格式
                    if len(audio_array) == 0:
                        raise ValueError("音频数组为空")
                    if audio_array.dtype != np.float32:
                        audio_array = audio_array.astype(np.float32)

                    print(
                        f"[调试] 准备传递给Whisper: shape={audio_array.shape}, dtype={audio_array.dtype}, sample_rate=16000")

                    # 使用numpy数组直接传递给Whisper，避免文件I/O和ffmpeg依赖
                    result = self.whisper_model.transcribe(
                        audio_array,
                        language="zh",  # 指定中文
                        fp16=False,  # 禁用fp16以提高兼容性
                        verbose=False,  # 减少输出
                        word_timestamps=False,  # 不需要词级时间戳
                        temperature=0.0,  # 降低随机性
                        best_of=1,  # 只生成一个结果
                        beam_size=1,  # 减少beam search
                        patience=1.0,  # 减少patience
                        length_penalty=1.0,
                        suppress_tokens=[-1],  # 抑制特殊token
                        initial_prompt="以下是普通话的句子。"  # 提示模型这是中文
                    )
                    print("[调试] 使用numpy数组方式识别成功")

            except Exception as e:
                # 如果numpy数组方式失败，回退到文件方式
                print(f"[调试] numpy数组方式失败，尝试文件方式: {e}")
                import tempfile
                import os
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                        tmp_file.write(audio_data)
                        tmp_path = tmp_file.name

                    # 使用优化的Whisper参数
                    result = self.whisper_model.transcribe(
                        tmp_path,
                        language="zh",
                        fp16=False,
                        verbose=False,
                        word_timestamps=False,
                        temperature=0.0,
                        best_of=1,
                        beam_size=1,
                        patience=1.0,
                        length_penalty=1.0,
                        suppress_tokens=[-1],
                        initial_prompt="以下是普通话的句子。"
                    )
                    print("[调试] 使用文件方式识别成功")
                except Exception as e2:
                    print(f"[错误] 文件方式也失败: {e2}")
                    result = None
                finally:
                    # 清理临时文件
                    try:
                        if tmp_path and os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                    except Exception:
                        pass

            # 检查result是否成功获取
            if result is None:
                print("[错误] Whisper识别失败：无法处理音频数据")
                return ""

            text = result.get("text", "").strip()
            cleaned_text = self._clean_whisper_text(text)

            if cleaned_text:
                print(f"[调试] Whisper识别成功: {cleaned_text}")
                return cleaned_text
            else:
                if text:
                    print(f"[调试] Whisper识别结果已被过滤（可能是噪音/广告语）: {text}")
                else:
                    print("[调试] Whisper识别结果为空或无效")
                return ""

        except Exception as e:
            print(f"[错误] Whisper识别失败: {e}")
            import traceback
            traceback.print_exc()
            return ""

    def start_listening(self):
        """开始监听语音"""
        if not SR_AVAILABLE:
            self.add_message("系统", "语音识别不可用，请安装 speech_recognition 和 pyaudio")
            return
        if self.is_listening:
            print("[调试] 已经在监听中，重新启动监听...")
            self.is_listening = False
            time.sleep(0.1)
        self.user_stopped = False
        print("[调试] 开始启动语音监听...")
        self.is_listening = True
        self.listen_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set("正在监听...")
        print("[调试] 语音监听已启动")

        def _listen_worker():
            try:
                r = sr.Recognizer()
                r.dynamic_energy_threshold = True
                r.energy_threshold = max(200, getattr(r, 'energy_threshold', 400))
                r.pause_threshold = 0.8
                r.non_speaking_duration = 0.5
                r.phrase_threshold = 0.5
                mic = sr.Microphone()
                with mic as source:
                    r.adjust_for_ambient_noise(source, duration=1.0)
                self.last_speech_time = time.time()
                print("[调试] 进入监听循环...")
                while self.is_listening:
                    if self.is_speaking:
                        current_time = time.time()
                        if current_time - self.tts_start_time < 0.5:
                            time.sleep(0.2)  # TTS刚开始，短暂等待
                            continue
                        # TTS播报中，减少日志输出，增加等待时间
                        time.sleep(0.5)  # 增加等待间隔，减少CPU占用和日志输出
                        continue
                    try:
                        print("[调试] 等待语音输入...")
                        with mic as source:
                            self.root.after(0, lambda: self.status_var.set("请说话..."))
                            audio = r.listen(source, timeout=None, phrase_time_limit=self.max_audio_duration)
                        try:
                            if self.is_speaking:
                                print("[调试] TTS播报中，跳过音频处理")
                                continue
                            audio_data = audio.get_wav_data()
                            if not self._is_valid_audio(audio_data):
                                print("[调试] 音频数据无效，跳过识别")
                                continue
                            self.root.after(0, lambda: self.status_var.set("识别中..."))
                            try:
                                if time.time() - self.last_speech_time > max(5.0, self.silence_threshold * 3):
                                    with mic as source2:
                                        r.adjust_for_ambient_noise(source2, duration=0.5)
                            except Exception:
                                pass
                            text = None
                            if self.whisper_initialized and not self.recognition_in_progress:
                                print("[调试] 提交Whisper异步识别...")
                                self.recognition_in_progress = True

                                def _whisper_callback(result_text):
                                    try:
                                        self.recognition_in_progress = False
                                        if result_text:
                                            filtered_text = self._clean_whisper_text(result_text)
                                            if filtered_text:
                                                print(f"[调试] Whisper异步识别成功: {filtered_text}")
                                                if len(filtered_text.strip()) >= 2:
                                                    self.last_speech_time = time.time()
                                                    self.root.after(0,
                                                                    lambda t=filtered_text: self.add_message("您", t))
                                                    self.root.after(0,
                                                                    lambda t=filtered_text: self.process_user_input(t))
                                            else:
                                                print(f"[调试] 识别结果已被过滤（可能是噪音）: {result_text}")
                                        else:
                                            print("[调试] Whisper异步识别失败或为空")
                                    except Exception as e:
                                        print(f"[错误] Whisper回调处理失败: {e}")
                                        self.recognition_in_progress = False

                                self.recognition_queue.put((audio, _whisper_callback))
                                continue
                        except sr.UnknownValueError:
                            if not self.is_speaking:
                                try:
                                    self.root.after(0, lambda: self.add_message("系统", "无法理解语音，请重试"))
                                except tk.TclError:
                                    pass
                            continue
                        except Exception as e:
                            try:
                                msg = f"识别服务错误: {e}"
                                self.root.after(0, lambda m=msg: self.add_message("系统", m))
                            except tk.TclError:
                                pass
                    except sr.WaitTimeoutError:
                        continue
                    except Exception as e:
                        if self.is_listening:
                            try:
                                self.root.after(0, lambda: self.add_message("系统", f"监听错误: {e}"))
                            except tk.TclError:
                                pass
            except Exception as e:
                try:
                    self.root.after(0, lambda: self.add_message("系统", f"启动麦克风失败: {e}"))
                    self.root.after(0, lambda: setattr(self, 'is_listening', False))
                    self.root.after(0, lambda: self.listen_btn.config(state=tk.NORMAL))
                    self.root.after(0, lambda: self.stop_btn.config(state=tk.DISABLED))
                    self.root.after(0, lambda: self.status_var.set("就绪"))
                except tk.TclError:
                    pass

        threading.Thread(target=_listen_worker, daemon=True).start()

    def force_restart_listening(self):
        """强制重启监听"""
        print("[调试] 强制重启监听...")
        try:
            if self.closed:
                return
            if getattr(self, 'user_stopped', False):
                print("[调试] 用户已停止，跳过重启监听")
                return
            try:
                if not self.root.winfo_exists():
                    return
            except Exception:
                return
            if getattr(self, '_restarting_listen', False):
                return
            self._restarting_listen = True
            if self.is_listening:
                self._restarting_listen = False
                return
            self.is_listening = False
            time.sleep(0.15)
            if not self.closed:
                self.start_listening()
        finally:
            def _reset_flag():
                self._restarting_listen = False

            try:
                self.root.after(300, _reset_flag)
            except tk.TclError:
                self._restarting_listen = False

    def stop_listening(self):
        """停止监听"""
        self.is_listening = False
        self.user_stopped = True
        self.listen_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("已停止")

    def process_user_input(self, text: str):
        """处理用户输入，调用LLM生成安抚回复"""
        self.conversation_history.append({"role": "user", "content": text})

        def _process_worker():
            try:
                self.root.after(0, lambda: self.status_var.set("分析中..."))
                reply = self.generate_talking_reply(text)
                if reply:
                    self.root.after(0, lambda: self.add_message("牛爷爷", reply))
                    self.speak(reply)
            except Exception as e:
                error_msg = f"处理失败: {e}"
                self.root.after(0, lambda: self.add_message("牛爷爷", error_msg))
                self.root.after(0, lambda: self.status_var.set("就绪"))

        threading.Thread(target=_process_worker, daemon=True).start()

    def generate_talking_reply(self, user_text: str) -> str:
        """使用LLM生成安抚回复"""
        try:
            from openai import OpenAI
            api_key = os.getenv("SILICONFLOW_API_KEY")
            if not api_key:
                return "抱歉，API密钥未配置"
            base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
            client = OpenAI(api_key=api_key, base_url=base_url)
            messages = [
                {
                    "role": "system",
                    "content": """你是一名面向农户的牛只健康与应激监测智能助手，
                                    长期服务于肉牛与奶牛养殖场，
                                    擅长结合 计算机视觉识别结果 + 养殖经验规则，
                                    为农户提供清晰、可执行、不过度吓人的建议。
                                    你不是医生，也不是科研人员，
                                    你是一个站在农户身边的“懂牛的技术员。

                               【根据消极状态调整语气】  
                                **应激 (stress)**：使用温和、提醒式语气，你永远不直接下诊断结论，只说：“可能”“建议检查”“有应激迹象”"     
                                """
                }
            ]
            condition_greeting = self._get_condition_greeting()
            messages.append({
                "role": "assistant",
                "content": condition_greeting
            })
            messages.extend(self.conversation_history[-6:])
            try:
                response = client.chat.completions.create(
                    model="Qwen/Qwen2.5-72B-Instruct",
                    messages=messages,
                    temperature=0.7,
                    max_tokens=1000
                )
                content = response.choices[0].message.content
                self.conversation_history.append({"role": "assistant", "content": content})
                return content
            except Exception as exc:
                raise RuntimeError(f"LLM调用失败: {exc}")
        except Exception as e:
            return f"生成回复失败: {e}"

    def start_conversation(self):
        """开始对话"""
        self.user_stopped = False
        self.is_speaking = False
        # 启用手动输入按钮
        try:
            self.manual_btn.config(state=tk.NORMAL)
        except Exception:
            pass
        try:
            if self.recognition_worker is None:
                self._start_recognition_worker()
        except Exception:
            pass
        try:
            if hasattr(self, '_restarting_listen') and self._restarting_listen:
                self._restarting_listen = False
        except Exception:
            pass
        self.start_listening()

    def stop_conversation(self):
        """停止对话"""
        self.user_stopped = True
        self.stop_listening()
        # 禁用手动输入按钮
        try:
            self.manual_btn.config(state=tk.DISABLED)
        except Exception:
            pass
        try:
            self.is_speaking = False
            if getattr(self, '_tts_play_obj', None) is not None:
                try:
                    self._tts_play_obj.stop()
                except Exception:
                    pass
                self._tts_play_obj = None
        except Exception:
            pass

    def open_manual_input(self):
        """打开手动输入对话框"""
        # 如果对话已停止，禁止手动输入
        if self.user_stopped or not self.is_listening:
            messagebox.showwarning("提示", "对话已停止，请先点击\"开始对话\"按钮")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("手动输入")
        dialog.geometry("500x400")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.geometry("+%d+%d" % (self.root.winfo_rootx() + 50, self.root.winfo_rooty() + 50))
        ttk.Label(dialog, text="请输入您想说的话：", font=("Arial", 12)).pack(pady=10)
        text_frame = ttk.Frame(dialog)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        text_entry = tk.Text(text_frame, height=6, wrap=tk.WORD, font=("Arial", 11))
        scrollbar = ttk.Scrollbar(text_frame, command=text_entry.yview)
        text_entry.configure(yscrollcommand=scrollbar.set)
        text_entry.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        btn_frame = ttk.Frame(dialog)
        btn_frame.pack(fill=tk.X, padx=20, pady=10)

        def send_text():
            text = text_entry.get("1.0", tk.END).strip()
            if text:
                self.add_message("您", text)
                self.process_user_input(text)
                dialog.destroy()
            else:
                messagebox.showwarning("提示", "请输入内容")

        ttk.Button(btn_frame, text="发送", command=send_text, style="Green.TButton").pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="取消", command=dialog.destroy, style="Gray.TButton").pack(side=tk.LEFT, padx=5)
        text_entry.bind("<Control-Return>", lambda e: send_text())
        text_entry.focus()

    def on_close(self):
        """关闭窗口"""
        self.closed = True
        self.is_listening = False
        try:
            if getattr(self, '_tts_play_obj', None) is not None:
                try:
                    self._tts_play_obj.stop()
                except Exception:
                    pass
                self._tts_play_obj = None
        except Exception:
            pass
        if self.recognition_worker is not None:
            try:
                try:
                    self.recognition_queue.put_nowait(None)
                except Exception:
                    self.recognition_queue.put(None)
                self.recognition_worker.join(timeout=0.5)
            except Exception as e:
                print(f"[调试] 停止识别工作线程失败: {e}")
            finally:
                self.recognition_worker = None
        try:
            self.parent_app.talking_window = None
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


class FaceDetectionApp:
    def on_chat_with_ai(self):
        """打开智能农场助手窗口（牛爷爷），已打开则置顶"""
        win = getattr(self, "talking_window", None)

        # 窗口不存在/已被关闭 -> 新建
        if win is None or getattr(win, "root", None) is None or (not win.root.winfo_exists()):
            self.talking_window = ConditionTalkingWindow(self, "助手模式", None)
            return

        # 窗口已存在 -> 置顶/聚焦
        try:
            win.root.deiconify()
            win.root.lift()
            win.root.focus_force()
        except Exception:
            pass

    """主应用程序：牛脸检测系统"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("牛脸应激识别与智能干预系统")
        self.root.geometry("1200x720")
        self.last_dets = []
        self.last_dets_ts = 0.0

        # 菜单栏
        self._init_menu_bar()

        # 模型和推理状态
        self.model = None
        self.condition_model = None
        self.weights_path = None
        self.condition_weights_path = None

        from ultralytics import YOLO
        import os

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # 自动加载检测模型
        self.weights_path = os.path.join(project_root, "cow-face.pt")
        if os.path.exists(self.weights_path):
            self.model = YOLO(self.weights_path)
            # self.lbl_weights.config(text=f"人脸检测: {os.path.basename(self.weights_path)}")
            print("检测模型已加载:", self.weights_path)
        else:
            print("未找到检测模型:", self.weights_path)

        # 自动加载应激分类模型
        self.condition_weights_path = os.path.join(project_root, "cow-stress.pt")
        if os.path.exists(self.condition_weights_path):
            self.condition_model = YOLO(self.condition_weights_path)
            # self.lbl_condition_weights.config(text=f"表情分类: {os.path.basename(self.condition_weights_path)}")
            print("分类模型已加载:", self.condition_weights_path)
        else:
            print("未找到分类模型:", self.condition_weights_path)

        self.conf_threshold = tk.DoubleVar(value=0.25)
        self.camera_index = tk.IntVar(value=0)
        self.is_running: bool = False
        self.capture = None
        self.worker_thread = None
        self.frame_lock = threading.Lock()
        self.last_frame_bgr = None
        self.stop_event = threading.Event()

        # 状态检测和安抚状态
        self.condition_talking_enabled = tk.BooleanVar(value=True)
        self.last_condition_check_time = 0
        self.condition_check_interval = 3.0
        self.talking_window = None
        self.talking_window = None

        # 应激分类标签（2类）
        self.condition_labels = ["正常", "应激"]
        self.condition_labels_en = ["Normal", "Stress"]
        self.negative_conditions = ["应激"]  # 只有“应激”才触发安抚

        # 指标
        self.current_fps: tk.StringVar = tk.StringVar(value="FPS: -")
        self.status_text: tk.StringVar = tk.StringVar(value="未加载模型")
        self.time_info_var = tk.StringVar(value="用时: - ms")
        self.thresh_info_var = tk.StringVar(value="阈值: 0.25")
        self.target_info_var = tk.StringVar(value="目标数: 0")
        self.thresh_value_var = tk.StringVar(value="0.25")
        self.condition_status_var = tk.StringVar(value="状态: -")

        # 输出目录
        self.output_dir = Path("runs/face_gui")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 历史记录
        self.history = []
        self.history_counter = 1

        # 跟踪器
        self.tracker = None

        # 保存状态
        self.last_annotated_image = None
        self.last_batch_dir = None
        self.last_video_path = None

        # 初始化状态记录器
        self.condition_recorder = ConditionRecorder()

        self._build_ui()
        self._refresh_model_labels()
        try:
            _ = self._get_cn_font(16)
        except Exception:
            pass
        try:
            self._init_freetype()
        except Exception:
            pass

    def _refresh_model_labels(self):
        import os

        # 牛脸检测模型
        if hasattr(self, "weights_label_var"):
            if self.weights_path:
                self.weights_label_var.set(f"牛脸检测: {os.path.basename(self.weights_path)}")
            else:
                self.weights_label_var.set("牛脸检测: 未选择")

        # 表情/应激分类模型
        if hasattr(self, "condition_weights_label_var"):
            if self.condition_weights_path:
                self.condition_weights_label_var.set(f"应激检测: {os.path.basename(self.condition_weights_path)}")
            else:
                self.condition_weights_label_var.set("应激检测: 未选择")

        # 状态栏（可选）
        if hasattr(self, "status_text"):
            if self.model and self.condition_model:
                self.status_text.set("模型已加载，准备检测")
            elif self.model:
                self.status_text.set("检测模型已加载，分类模型未加载")
            else:
                self.status_text.set("未加载模型")

    import tkinter as tk
    from tkinter import ttk

    def _build_ui(self):
        """构建用户界面"""
        try:
            _big_font = tkfont.nametofont("TkDefaultFont").copy()
            _base_size = int(_big_font.cget("size")) if _big_font.cget("size").isdigit() else 10
            _big_font.configure(size=_base_size + 6, weight="bold")
            # header = tk.Label(self.root, text="牛脸应激识别与智能干预系统", font=_big_font)
            header = tk.Label(self.root, text="牛脸应激识别与智能干预系统", font=("Segoe UI", 24, "bold"))

        except Exception:
            header = tk.Label(self.root, text="牛脸应激识别与智能干预系统", font=("Segoe UI", 24, "bold"))
        header.pack(side=tk.TOP, fill=tk.X, padx=12, pady=(10, 4))

        # 创建标签页控件
        notebook = ttk.Notebook(self.root)
        notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=12, pady=6)

        # 创建每一个标签页
        tab_controls = ttk.Frame(notebook)
        notebook.add(tab_controls, text="控制面板")

        tab_file = ttk.Frame(notebook)
        notebook.add(tab_file, text="图片/视频检测")

        tab_chat = ttk.Frame(notebook)
        notebook.add(tab_chat, text="智能对话")

        tab_data = ttk.Frame(notebook)
        notebook.add(tab_data, text="数据管理")

        tab_camera = ttk.Frame(notebook)
        notebook.add(tab_camera, text="摄像头控制")

        # 控制面板页面
        weights_col = ttk.Frame(tab_controls)
        weights_col.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(weights_col, text="牛脸检测权重", command=self.on_select_weights, style="Teal.TButton").pack(
            side=tk.TOP, anchor=tk.W)
        self.weights_label_var = tk.StringVar(value="牛脸检测: 未选择")
        self.weights_label = ttk.Label(weights_col, textvariable=self.weights_label_var, wraplength=260, anchor=tk.W,
                                       justify=tk.LEFT)
        self.weights_label.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(weights_col, text="应激检测权重", command=self.on_select_condition_weights,
                   style="Purple.TButton").pack(side=tk.TOP, anchor=tk.W, pady=(5, 0))
        self.condition_weights_label_var = tk.StringVar(value="应激检测: 未选择")
        self.condition_weights_label = ttk.Label(weights_col, textvariable=self.condition_weights_label_var,
                                                 wraplength=260, anchor=tk.W, justify=tk.LEFT)
        self.condition_weights_label.pack(side=tk.TOP, fill=tk.X)

        # Threshold Controls
        ttk.Label(tab_controls, text="阈值").pack(side=tk.LEFT, padx=(16, 8))
        self.threshold_scale = ttk.Scale(tab_controls, from_=0.05, to=0.95, orient=tk.HORIZONTAL,
                                         variable=self.conf_threshold,
                                         command=lambda _=None: self._on_threshold_change())
        self.threshold_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        ttk.Label(tab_controls, textvariable=self.thresh_value_var, width=5).pack(side=tk.LEFT, padx=(8, 12))

        ttk.Label(tab_controls, textvariable=self.current_fps).pack(side=tk.LEFT, padx=(8, 8))
        ttk.Label(tab_controls, textvariable=self.condition_status_var).pack(side=tk.LEFT, padx=(8, 8))

        # 图片/视频检测页面
        fc_row1 = ttk.Frame(tab_file)
        fc_row1.pack(side=tk.TOP, fill=tk.X, padx=6, pady=2)
        self.btn_open_image = ttk.Button(fc_row1, text="打开图片", command=self.on_detect_image, style="Blue.TButton")
        self.btn_open_image.pack(side=tk.LEFT, padx=(0, 4), fill=tk.X, expand=True)
        self.btn_select_video = ttk.Button(fc_row1, text="选择视频", command=self.on_select_video_detect,
                                           style="Orange.TButton")
        self.btn_select_video.pack(side=tk.LEFT, padx=(0, 0), fill=tk.X, expand=True)

        fc_row2 = ttk.Frame(tab_file)
        fc_row2.pack(side=tk.TOP, fill=tk.X, padx=6, pady=2)
        ttk.Button(fc_row2, text="保存结果图/视频", command=self.on_save_result, style="Green.TButton").pack(
            side=tk.LEFT, padx=(0, 4), fill=tk.X, expand=True)
        ttk.Button(fc_row2, text="导出检测信息", command=self.on_export_info, style="Teal.TButton").pack(side=tk.LEFT,
                                                                                                         padx=(0, 0),
                                                                                                         fill=tk.X,
                                                                                                         expand=True)

        # 智能对话页面
        ttk.Button(tab_chat, text="和牛爷爷对话", command=self.on_chat_with_ai, style="DarkBlue.TButton").pack(
            side=tk.TOP, fill=tk.X, padx=8, pady=6)

        # 数据管理页面
        data_row1 = ttk.Frame(tab_data)
        data_row1.pack(side=tk.TOP, fill=tk.X, padx=6, pady=2)
        ttk.Button(data_row1, text="状态统计", command=self.on_show_statistics, style="Purple.TButton").pack(
            side=tk.LEFT, padx=(0, 4), fill=tk.X, expand=True)
        ttk.Button(data_row1, text="导出数据", command=self.on_export_data, style="Teal.TButton").pack(side=tk.LEFT,
                                                                                                       padx=(0, 0),
                                                                                                       fill=tk.X,
                                                                                                       expand=True)

        # 数据清理按钮
        data_row2 = ttk.Frame(tab_data)
        data_row2.pack(side=tk.TOP, fill=tk.X, padx=6, pady=(0, 2))
        ttk.Button(data_row2, text="清理数据", command=self.on_clear_data, style="Red.TButton").pack(side=tk.LEFT,
                                                                                                     fill=tk.X,
                                                                                                     expand=True)

        # 摄像头控制页面
        cam_controls = ttk.LabelFrame(tab_camera, text="应激实时检测", style="Bold.TLabelframe")
        cam_controls.pack(side=tk.LEFT, padx=(12, 8))

        ttk.Label(cam_controls, text="摄像头ID").pack(side=tk.LEFT, padx=(0, 8))
        self.cam_entry = ttk.Entry(cam_controls, textvariable=self.camera_index, width=4)
        self.cam_entry.pack(side=tk.LEFT)

        self.start_btn = ttk.Button(cam_controls, text="开始摄像头", command=self.on_start_camera,
                                    style="Green.TButton")
        self.start_btn.pack(side=tk.LEFT, padx=(12, 6))

        self.stop_btn = ttk.Button(cam_controls, text="停止", command=self.on_stop_camera, state=tk.DISABLED,
                                   style="Red.TButton")
        self.stop_btn.pack(side=tk.LEFT, padx=(6, 6))

        ttk.Checkbutton(cam_controls, text="自动状态对话", variable=self.condition_talking_enabled).pack(side=tk.LEFT,
                                                                                                         padx=(12, 8))

        # Information Display
        body = ttk.Frame(self.root)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.canvas = tk.Label(body, bg="#111111")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Information Frame
        info_frame = ttk.LabelFrame(body, text="检测信息", style="Bold.TLabelframe")
        info_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        ttk.Label(info_frame, textvariable=self.current_fps).pack(anchor=tk.W, padx=12, pady=(6, 2))
        ttk.Label(info_frame, textvariable=self.condition_status_var).pack(anchor=tk.W, padx=12, pady=2)
        ttk.Label(info_frame, textvariable=self.target_info_var).pack(anchor=tk.W, padx=12, pady=2)

        # Treeview for Detection Information
        cols = ("id", "condition", "cls_conf", "det_conf", "x1", "y1", "x2", "y2")
        self.dets_tv = ttk.Treeview(info_frame, columns=cols, show="headings", height=14)
        headers = [
            ("id", "序号"),
            ("condition", "状态"),
            ("cls_conf", "分类置信度"),
            ("det_conf", "检测置信度"),
            ("x1", "x1"), ("y1", "y1"), ("x2", "x2"), ("y2", "y2")
        ]
        for key, txt in headers:
            self.dets_tv.heading(key, text=txt)
            self.dets_tv.column(key, width=90, anchor=tk.W if key != "condition" else "center")

        self.dets_tv.pack(side=tk.LEFT, fill=tk.Y, padx=(12, 0), pady=(0, 12))
        sb_tv = ttk.Scrollbar(info_frame, orient=tk.VERTICAL, command=self.dets_tv.yview)
        self.dets_tv.configure(yscrollcommand=sb_tv.set)
        sb_tv.pack(side=tk.RIGHT, fill=tk.Y, pady=(0, 12))

        # Status Bar
        status_bar = ttk.Frame(self.root)
        status_bar


    def _init_menu_bar(self):
        """初始化菜单栏"""
        try:
            menubar = tk.Menu(self.root)

            # 数据菜单
            data_menu = tk.Menu(menubar, tearoff=0)
            data_menu.add_command(label="状态统计可视化", command=self.on_show_statistics)
            data_menu.add_separator()
            data_menu.add_command(label="导出数据 (CSV)", command=lambda: self.on_export_data("csv"))
            data_menu.add_command(label="导出数据 (JSON)", command=lambda: self.on_export_data("json"))
            if PANDAS_AVAILABLE:
                data_menu.add_command(label="导出数据 (Excel)", command=lambda: self.on_export_data("excel"))
            menubar.add_cascade(label="数据管理", menu=data_menu)

            help_menu = tk.Menu(menubar, tearoff=0)
            help_menu.add_command(label="关于", command=lambda: messagebox.showinfo("关于", "状态识别与安抚系统"))
            help_menu.add_separator()
            help_menu.add_command(label="退出", command=self.root.destroy)
            menubar.add_cascade(label="帮助", menu=help_menu)
            self.root.config(menu=menubar)
        except Exception:
            pass

    def _on_window_resize(self, event):
        """窗口大小变化事件处理"""
        # 清除显示尺寸缓存，强制重新计算缩放
        if hasattr(self, '_last_display_size'):
            self._last_display_size = None

    def _on_threshold_change(self):
        """阈值改变事件"""
        try:
            val = float(self.conf_threshold.get())
            self.thresh_info_var.set(f"阈值: {val:.2f}")
            self.thresh_value_var.set(f"{val:.2f}")
        except Exception:
            self.thresh_info_var.set("阈值: -")
            self.thresh_value_var.set("")

    def on_select_weights(self):
        """选择权重文件"""
        path = filedialog.askopenfilename(
            title="选择YOLO权重文件",
            filetypes=[("PyTorch Weights", "*.pt"), ("All Files", "*.*")],
            initialdir=str(Path.cwd())
        )
        if not path:
            return
        self.weights_path = Path(path)
        self._update_weights_display()
        self._load_model_async()

    def on_select_condition_weights(self):
        """选择状态分类权重文件"""
        path = filedialog.askopenfilename(
            title="选择状态分类权重文件",
            filetypes=[("PyTorch Weights", "*.pt"), ("All Files", "*.*")],
            initialdir=str(Path.cwd())
        )
        if not path:
            return
        self.condition_weights_path = Path(path)
        self._update_condition_weights_display()
        self._load_condition_model_async()

    def on_start_camera(self):
        """开始摄像头"""
        if self.model is None:
            messagebox.showwarning("提示", "请先选择并加载牛脸检测模型权重！")
            return
        if self.condition_model is None:
            messagebox.showwarning("提示", "请先选择并加载应激检测模型权重！")
            return
        if self.is_running:
            return
        index = int(self.camera_index.get())
        self.capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.capture.isOpened():
            messagebox.showerror("错误", f"无法打开摄像头 {index}")
            return
        self.is_running = True
        self.stop_event.clear()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_text.set("实时检测中… 按 Esc 停止")
        self.worker_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.worker_thread.start()

    def on_stop_camera(self):
        """停止摄像头"""
        if not self.is_running:
            return
        self.is_running = False
        self.stop_event.set()
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_text.set("已停止")
        if self.capture is not None:
            try:
                self.capture.release()
            except Exception:
                pass
            self.capture = None

    def on_save_result(self):
        """保存最近的结果图或提示视频保存位置"""
        try:
            if getattr(self, 'last_annotated_image', None) is not None:
                save_dir = self.output_dir / 'images'
                try:
                    save_dir.mkdir(parents=True, exist_ok=True)
                except Exception:
                    pass
                ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                out_path = save_dir / f'result_{ts}.jpg'
                ok = cv2.imwrite(str(out_path), self.last_annotated_image)
                if ok:
                    messagebox.showinfo('已保存', f'结果图片已保存到:\n{out_path}')
                    return
            if getattr(self, 'last_video_path', None):
                messagebox.showinfo('视频已生成', f'带检测框视频路径:\n{self.last_video_path}')
            else:
                messagebox.showwarning('无可保存结果', '当前没有可保存的结果图或视频')
        except Exception as e:
            messagebox.showerror('保存失败', f'保存结果失败: {e}')

    def on_export_info(self):
        """导出右侧检测信息为CSV"""
        try:
            rows = []
            col_order = ("id", "condition", "cls_conf", "det_conf", "x1", "y1", "x2", "y2")
            for iid in self.dets_tv.get_children():
                vals = self.dets_tv.item(iid, 'values')
                vals = list(vals) + [""] * max(0, len(col_order) - len(vals))
                rows.append(vals[:len(col_order)])
            if not rows:
                messagebox.showwarning('无数据', '当前信息表为空')
                return
            save_dir = self.output_dir / 'exports'
            try:
                save_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            out_path = save_dir / f'detections_{ts}.csv'
            import csv
            with open(out_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(list(col_order))
                for r in rows:
                    writer.writerow(r)
            messagebox.showinfo('已导出', f'检测信息已导出到:\n{out_path}')
        except Exception as e:
            messagebox.showerror('导出失败', f'导出检测信息失败: {e}')

    def on_show_statistics(self):
        """显示状态统计可视化"""
        try:
            ConditionVisualizer(self.root, self.condition_recorder)
        except Exception as e:
            messagebox.showerror("错误", f"打开统计窗口失败: {e}")

    def on_export_data(self, format_type: str = None):
        """导出状态数据"""
        if format_type is None:
            # 弹出选择对话框
            dialog = tk.Toplevel(self.root)
            dialog.title("导出数据")
            dialog.geometry("300x400")
            dialog.transient(self.root)
            dialog.grab_set()

            ttk.Label(dialog, text="选择导出格式：", font=("Arial", 12)).pack(pady=20)

            btn_frame = ttk.Frame(dialog)
            btn_frame.pack(pady=20)

            ttk.Button(btn_frame, text="CSV", command=lambda: (self._do_export("csv"), dialog.destroy()),
                       style="Blue.TButton", width=15).pack(pady=5)
            ttk.Button(btn_frame, text="JSON", command=lambda: (self._do_export("json"), dialog.destroy()),
                       style="Green.TButton", width=15).pack(pady=5)
            if PANDAS_AVAILABLE:
                ttk.Button(btn_frame, text="Excel", command=lambda: (self._do_export("excel"), dialog.destroy()),
                           style="Orange.TButton", width=15).pack(pady=5)
            ttk.Button(btn_frame, text="取消", command=dialog.destroy, style="Gray.TButton", width=15).pack(pady=5)
        else:
            self._do_export(format_type)

    def on_clear_data(self):
        """清理状态数据库中的所有记录"""
        try:
            if not messagebox.askyesno("确认清理", "确定要清空所有历史状态记录吗？该操作不可恢复！"):
                return
            ok = self.condition_recorder.clear_all_records()
            if ok:
                messagebox.showinfo("完成", "所有历史状态记录已清空。")
            else:
                messagebox.showerror("错误", "清空状态记录失败，请查看控制台日志。")
        except Exception as e:
            messagebox.showerror("错误", f"清空状态记录失败: {e}")

    def _do_export(self, format_type: str):
        """执行导出操作"""
        try:
            # 选择保存路径
            if format_type == "csv":
                filepath = filedialog.asksaveasfilename(
                    title="导出为CSV",
                    defaultextension=".csv",
                    filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
                )
                if filepath:
                    if self.condition_recorder.export_to_csv(filepath):
                        messagebox.showinfo("成功", f"数据已导出到:\n{filepath}")
                    else:
                        messagebox.showerror("失败", "导出失败，请检查数据是否存在")
            elif format_type == "json":
                filepath = filedialog.asksaveasfilename(
                    title="导出为JSON",
                    defaultextension=".json",
                    filetypes=[("JSON文件", "*.json"), ("所有文件", "*.*")]
                )
                if filepath:
                    if self.condition_recorder.export_to_json(filepath):
                        messagebox.showinfo("成功", f"数据已导出到:\n{filepath}")
                    else:
                        messagebox.showerror("失败", "导出失败，请检查数据是否存在")
            elif format_type == "excel":
                if not PANDAS_AVAILABLE:
                    messagebox.showwarning("警告", "pandas未安装，无法导出Excel")
                    return
                filepath = filedialog.asksaveasfilename(
                    title="导出为Excel",
                    defaultextension=".xlsx",
                    filetypes=[("Excel文件", "*.xlsx"), ("所有文件", "*.*")]
                )
                if filepath:
                    if self.condition_recorder.export_to_excel(filepath):
                        messagebox.showinfo("成功", f"数据已导出到:\n{filepath}")
                    else:
                        messagebox.showerror("失败", "导出失败，请检查数据是否存在")
        except Exception as e:
            messagebox.showerror("错误", f"导出失败: {e}")

    def _load_model_async(self):
        """异步加载模型"""
        if YOLO is None:
            messagebox.showerror("错误", f"未安装ultralytics: {_import_error}")
            return
        if not self.weights_path or not self.weights_path.exists():
            messagebox.showerror("错误", "权重文件不存在")
            return
        self.status_text.set("正在加载模型…")

        def _worker():
            try:
                import torch
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                model = YOLO(str(self.weights_path))
                if hasattr(model, 'device'):
                    model.to(device)
                print(f"[调试] 模型加载到设备: {device}")
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("错误", f"加载模型失败: {exc}"))
                self.root.after(0, lambda: self.status_text.set("模型加载失败"))
                return
            self.model = model
            try:
                self.class_names = getattr(model, "names", None)
            except Exception:
                self.class_names = None
            device_info = f"模型已加载，准备检测 (设备: {device})"
            self.root.after(0, lambda: self.status_text.set(device_info))

        threading.Thread(target=_worker, daemon=True).start()

    def _load_condition_model_async(self):
        """异步加载应激检测模型"""
        if YOLO is None:
            messagebox.showerror("错误", f"未安装ultralytics: {_import_error}")
            return
        if not self.condition_weights_path or not self.condition_weights_path.exists():
            messagebox.showerror("错误", "应激检测权重文件不存在")
            return
        self.status_text.set("正在加载应激检测模型…")

        def _worker():
            try:
                import torch
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                condition_model = YOLO(str(self.condition_weights_path))
                if hasattr(condition_model, 'device'):
                    condition_model.to(device)
                print(f"[调试] 应激检测模型加载到设备: {device}")
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("错误", f"加载应激检测模型失败: {exc}"))
                self.root.after(0, lambda: self.status_text.set("应激检测模型加载失败"))
                return
            self.condition_model = condition_model
            device_info = f"应激检测模型已加载，准备检测 (设备: {device})"
            self.root.after(0, lambda: self.status_text.set(device_info))

        threading.Thread(target=_worker, daemon=True).start()

    def _camera_loop(self):
        """摄像头循环"""
        prev_time = time.perf_counter()
        ema_fps = None

        while not self.stop_event.is_set():
            ok, frame = self.capture.read() if self.capture is not None else (False, None)
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            t0 = time.perf_counter()
            try:
                results = self.model.predict(
                    source=frame,  # 直接传BGR
                    conf=float(self.conf_threshold.get()),
                    verbose=False
                )
            except Exception as exc:
                self.root.after(0, self._update_info_table, dets)

                results = []

            annotated_bgr, num_faces, dets = self._draw_detections(frame, results)
            if dets:  # 只保存“有效检测”
                self.last_dets = dets
                self.last_dets_ts = time.time()

            # 记录状态到数据库
            if dets:
                for det in dets:
                    condition = det.get("condition", "")
                    conf = det.get("cls_conf", det.get("conf", 0.0))
                    if condition:
                        self.condition_recorder.record_condition(condition, conf, "camera", num_faces)

            t1 = time.perf_counter()
            dt = t1 - prev_time
            prev_time = t1
            inst_fps = 1.0 / max(dt, 1e-6)
            ema_fps = inst_fps if ema_fps is None else (0.9 * ema_fps + 0.1 * inst_fps)
            elapsed_ms = (t1 - t0) * 1000.0

            self.root.after(0, self.current_fps.set, f"FPS: {ema_fps:.1f}")
            self.root.after(0, self.target_info_var.set, f"目标数: {len(dets)}")
            if getattr(self, 'talking_window', None) is None:
                self.root.after(0, self._update_info_table, dets)
            else:
                print("[调试] 对话窗口已打开，跳过表格更新")

            if self.condition_talking_enabled.get() and num_faces > 0:
                now = time.perf_counter()
                if now - self.last_condition_check_time > self.condition_check_interval:
                    self.last_condition_check_time = now
                    should_check = False
                    try:
                        if getattr(self, 'talking_window', None) is None:
                            should_check = True
                        else:
                            try:
                                self.talking_window.root.winfo_exists()
                                should_check = False
                            except:
                                self.talking_window = None
                                should_check = True
                    except:
                        should_check = True

                    if should_check:
                        threading.Thread(target=self._check_and_talk_condition, args=(frame,), daemon=True).start()


            # 显示画面，随窗口大小自动缩放
            disp_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(disp_rgb)

            # 获取canvas的实际大小（如果canvas还未初始化，使用默认值）
            try:
                canvas_width = max(1, self.canvas.winfo_width())
                canvas_height = max(1, self.canvas.winfo_height())
            except tk.TclError:
                # Canvas还未初始化，使用默认值
                canvas_width = 960
                canvas_height = 540

            # 计算缩放比例，保持宽高比
            img_width, img_height = img.size
            if canvas_width > 1 and canvas_height > 1:
                scale_w = canvas_width / img_width
                scale_h = canvas_height / img_height
                scale = min(scale_w, scale_h)  # 选择较小的比例以保持宽高比

                # 计算缩放后的尺寸
                new_width = int(img_width * scale)
                new_height = int(img_height * scale)

                # 只有当尺寸变化时才重新缩放（优化性能）
                target_size = (new_width, new_height)
                if not hasattr(self, '_last_display_size') or self._last_display_size != target_size:
                    img = img.resize(target_size, Image.LANCZOS)
                    self._last_display_size = target_size
                elif img.size != target_size:
                    img = img.resize(target_size, Image.LANCZOS)
            else:
                # Canvas尺寸无效，使用thumbnail方式
                img.thumbnail((canvas_width, canvas_height), Image.LANCZOS)

            imgtk = ImageTk.PhotoImage(image=img)
            self.canvas.imgtk = imgtk
            self.root.after(0, self.canvas.configure, {"image": imgtk})

            with self.frame_lock:
                self.last_frame_bgr = annotated_bgr
                try:
                    self.last_annotated_image = annotated_bgr.copy()
                except Exception:
                    pass

    def _check_and_talk_condition(self, frame: np.ndarray):
        """检测状态并触发对话"""
        try:
            print(f"[调试] 开始状态检测...")
            face_crop = self._get_main_face_crop(frame)
            if face_crop is None:
                print(f"[调试] 未检测到牛脸")
                return
            condition, emo_conf = self._analyze_condition_from_frame(face_crop)
            print(f"[调试] 识别到的状态: {condition} (置信度: {emo_conf:.3f})")

            if condition and self._is_negative_condition(condition):
                print(f"[调试] 检测到负面状态: {condition}")
                print(f"[调试] 触发安抚窗口...")
                self.root.after(0, self._open_talking_window, condition, face_crop)
            elif condition:
                print(f"[调试] 非负面状态: {condition}")
        except Exception as e:
            print(f"[错误] 应激检测失败: {e}")
            import traceback
            traceback.print_exc()

    def _get_cls_name(self, idx: int) -> str:
        """从分类模型的 names 里取出 idx 对应的类别名（normal/stress）"""
        names = getattr(self.condition_model, "names", None)
        if isinstance(names, dict):
            return str(names.get(idx, str(idx)))
        if isinstance(names, (list, tuple)) and 0 <= idx < len(names):
            return str(names[idx])
        return str(idx)

    def _map_stress_label_cn(self, raw: str) -> str:
        """把模型输出的 raw 名称映射成中文：normal->正常, stress->应激"""
        s = str(raw).strip().lower()
        if s in ("1", "stress") or "stress" in s:
            return "应激"
        if s in ("0", "normal") or "normal" in s:
            return "正常"
        # 如果模型名字本来就是中文，就原样返回
        return str(raw)

    def _analyze_condition_from_frame(self, frame: np.ndarray) -> Tuple[Optional[str], float]:
        """使用 cow-stress.pt 对牛脸进行‘正常/应激’分类，返回(中文标签, 置信度)"""
        try:
            if self.condition_model is None:
                print("[警告] 应激分类模型未加载")
                return None, 0.0

            results = self.condition_model.predict(source=frame, conf=0.1, verbose=False)
            if not results:
                return None, 0.0

            r0 = results[0]
            if not hasattr(r0, "probs") or r0.probs is None:
                return None, 0.0

            # 兼容不同ultralytics版本的 probs
            if hasattr(r0.probs, "top1") and hasattr(r0.probs, "top1conf"):
                idx = int(r0.probs.top1)
                conf = float(r0.probs.top1conf)
            else:
                probs = r0.probs.data.cpu().numpy()
                idx = int(probs.argmax())
                conf = float(probs[idx])

            raw_name = self._get_cls_name(idx)  # 通常是 normal / stress
            label_cn = self._map_stress_label_cn(raw_name)

            print(f"[调试] 应激分类: {raw_name} -> {label_cn} (conf={conf:.3f})")
            return label_cn, conf

        except Exception as e:
            print(f"[错误] 应激分类异常: {e}")
            import traceback
            traceback.print_exc()
            return None, 0.0

    def _is_negative_condition(self, condition: str) -> bool:
        """现在只把‘应激’当作需要触发安抚的状态"""
        if not condition:
            return False
        return "应激" in str(condition)

    def _get_main_face_crop(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """获取主要牛脸裁剪"""
        try:
            results = self.model.predict(
                source=frame,  # 直接传BGR
                conf=float(self.conf_threshold.get()),
                verbose=False
            )

            if not results:
                return None
            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0:
                return None
            max_area = 0
            max_box = None
            xyxy = boxes.xyxy.cpu().numpy()
            for box in xyxy:
                x1, y1, x2, y2 = box.astype(int)
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    max_box = (x1, y1, x2, y2)
            if max_box:
                x1, y1, x2, y2 = max_box
                width = x2 - x1
                height = y2 - y1
                expand_w = int(width * 0.2)
                expand_h = int(height * 0.2)
                x1_expanded = max(0, x1 - expand_w)
                y1_expanded = max(0, y1 - expand_h)
                x2_expanded = min(frame.shape[1], x2 + expand_w)
                y2_expanded = min(frame.shape[0], y2 + expand_h)
                crop = frame[y1_expanded:y2_expanded, x1_expanded:x2_expanded]
                print(
                    f"[调试] 牛脸区域扩展: 原始({x1},{y1},{x2},{y2}) -> 扩展({x1_expanded},{y1_expanded},{x2_expanded},{y2_expanded})")
                return crop
            return None
        except Exception as e:
            print(f"[错误] 获取牛脸裁剪失败: {e}")
            return None

    def _open_talking_window(self, condition: str, face_image: np.ndarray):
        """打开对话窗口"""
        try:
            # 如果窗口存在但已经被关闭 -> 置空
            if getattr(self, 'talking_window', None) is not None:
                try:
                    if not self.talking_window.root.winfo_exists():
                        self.talking_window = None
                except Exception:
                    self.talking_window = None

            if self.talking_window is None:
                # 1) 更新状态栏（你这里用的是 condition_status_var，若没有就用 emotion_status_var）
                try:
                    self.condition_status_var.set(f"状态: {condition} → 对话中")
                except Exception:
                    try:
                        self.emotion_status_var.set(f"情绪: {condition} → 对话中")
                    except Exception:
                        pass

                # 2) 关键：弹窗前把表格固定在“最后一次有效 dets”
                #    不要重算！不要插 0！
                try:
                    if getattr(self, "last_dets", None):
                        self._update_info_table(self.last_dets)
                except Exception:
                    pass

                # 3) 打开对话窗口
                self.talking_window = ConditionTalkingWindow(self, condition, face_image)

                # 4) 你如果想弹窗后停摄像头可以保留
                try:
                    if self.is_running:
                        self.on_stop_camera()
                except Exception:
                    pass

                # 5) 画面停留在最后一帧（可选）
                try:
                    if getattr(self, 'last_frame_bgr', None) is not None:
                        bgr = self.last_frame_bgr
                        disp_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(disp_rgb)
                        max_w = self.canvas.winfo_width() or 960
                        max_h = self.canvas.winfo_height() or 540
                        img.thumbnail((max_w, max_h), Image.LANCZOS)
                        imgtk = ImageTk.PhotoImage(image=img)
                        self.canvas.imgtk = imgtk
                        self.canvas.configure(image=imgtk)
                except Exception:
                    pass

            else:
                # 已存在就置顶
                try:
                    self.talking_window.root.deiconify()
                    self.talking_window.root.lift()
                    self.talking_window.root.focus_force()
                except Exception:
                    pass

        except Exception as e:
            print(f"打开对话窗口失败: {e}")

    def _update_table_with_condition(self, condition_cn: str):
        """用指定状态更新右侧表格，确保与状态栏一致"""
        try:
            self.dets_tv.delete(*self.dets_tv.get_children())
            if getattr(self, 'last_frame_bgr', None) is not None and self.model is not None:
                try:
                    results = self.model.predict(
                        source=self.last_frame_bgr,  # 直接传BGR
                        conf=float(self.conf_threshold.get()),
                        verbose=False
                    )
                    if results and getattr(results[0], 'boxes', None) is not None and len(results[0].boxes) > 0:
                        xyxy = results[0].boxes.xyxy.cpu().numpy()
                        confs = results[0].boxes.conf.cpu().numpy() if hasattr(results[0].boxes, 'conf') else None
                        for i, box in enumerate(xyxy.astype(int), start=1):
                            x1, y1, x2, y2 = box
                            conf = float(confs[i - 1]) if confs is not None and i - 1 < len(confs) else 0.0
                            emo_disp = self._format_condition_display(condition_cn)
                            det_conf = float(confs[i - 1]) if confs is not None and i - 1 < len(confs) else 0.0
                            cls_conf = 0.0  # 这里如果你想算，也可以再crop一次再调用 _analyze_condition_from_frame
                            self.dets_tv.insert("", tk.END, values=(
                                i, emo_disp, f"{cls_conf:.2f}", f"{det_conf:.2f}", x1, y1, x2, y2
                            ))


                    else:
                        emo_disp = self._format_condition_display(condition_cn)
                        self.dets_tv.insert("", tk.END, values=(1, emo_disp, "0.00", "0.00", 0, 0, 0, 0))

                except Exception:
                    emo_disp = self._format_condition_display(condition_cn)
                    self.dets_tv.insert("", tk.END, values=(1, emo_disp, "0.00", "0.00", 0, 0, 0, 0))

            else:
                emo_disp = self._format_condition_display(condition_cn)
                self.dets_tv.insert("", tk.END, values=(1, emo_disp, "0.00", "0.00", 0, 0, 0, 0))

        except Exception as e:
            print(f"更新表格失败: {e}")

    def _format_condition_display(self, condition_cn: str) -> str:
        """格式化状态显示为 English（中文）格式"""
        try:
            if condition_cn and hasattr(self, 'condition_labels') and hasattr(self,
                                                                              'condition_labels_en') and condition_cn in self.condition_labels:
                idx = self.condition_labels.index(condition_cn)
                emo_en = self.condition_labels_en[idx] if 0 <= idx < len(self.condition_labels_en) else condition_cn
                result = f"{emo_en}（{condition_cn}）"
                return result
            else:
                return condition_cn
        except Exception as e:
            return condition_cn

    def _draw_detections(self, frame_bgr: np.ndarray, results: list):
        """绘制检测框：状态 + 分类置信度 + 检测置信度"""
        annotated = frame_bgr.copy()
        detections = []
        num = 0

        if not results:
            return annotated, num, detections

        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return annotated, num, detections

        xyxy = boxes.xyxy.cpu().numpy()
        det_confs = boxes.conf.cpu().numpy() if hasattr(boxes, "conf") else None
        cls_ids = boxes.cls.cpu().numpy() if hasattr(boxes, "cls") else None
        if det_confs is None:
            return annotated, num, detections

        for i, ((x1, y1, x2, y2), det_c) in enumerate(zip(xyxy.astype(int), det_confs), start=1):
            # 1) 画检测框
            color = (0, 200, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            det_conf = float(det_c)

            # 2) 做应激分类（建议用“扩展crop”，更稳定）
            condition = ""
            cls_conf = 0.0
            try:
                w = x2 - x1
                h = y2 - y1
                mx = int(w * 0.2)
                my = int(h * 0.2)
                x1e = max(0, x1 - mx);
                y1e = max(0, y1 - my)
                x2e = min(frame_bgr.shape[1], x2 + mx);
                y2e = min(frame_bgr.shape[0], y2 + my)
                face = frame_bgr[y1e:y2e, x1e:x2e]

                if face.size > 0:
                    emo, emo_c = self._analyze_condition_from_frame(face)
                    if emo:
                        condition = emo
                        cls_conf = float(emo_c)
            except Exception:
                pass

            # 3) 画文字
            # condition 现在是中文："正常" 或 "应激"
            emo_show = condition  # 默认用原值

            # 如果是中文标签，就换成英文
            if condition == "正常":
                emo_show = "Normal"
            elif condition == "应激":
                emo_show = "Stress"

            label_txt = f"{emo_show or '-'} {cls_conf:.2f} | det {det_conf:.2f}"

            try:
                ok = self._draw_text_cn_freetype(annotated, label_txt, (x1, y1), color)
            except Exception:
                ok = False
            if not ok:
                try:
                    cv2.putText(annotated, label_txt, (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(annotated, label_txt, (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                except Exception:
                    pass

            # 4) 组装 det
            det = {
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "condition": condition,
                "cls_conf": cls_conf,
                "det_conf": det_conf,
            }
            if cls_ids is not None and (i - 1) < len(cls_ids):
                try:
                    det["cls"] = int(cls_ids[i - 1])
                except Exception:
                    pass

            detections.append(det)
            num += 1

        return annotated, num, detections

    def _update_info_table(self, dets):
        """更新信息表格（状态 + 分类置信度 + 检测置信度）"""
        try:
            self.dets_tv.delete(*self.dets_tv.get_children())

            for i, d in enumerate(dets or [], start=1):
                box = d.get("box", None)
                if not box or len(box) != 4:
                    continue  # 没框就别插“0框”

                # 兼容 condition / emotion 两种字段
                status = d.get("condition") or d.get("emotion") or ""

                try:
                    status_disp = self._format_condition_display(status)
                except Exception:
                    status_disp = status

                cls_conf = float(d.get("cls_conf", 0.0))
                det_conf = float(d.get("det_conf", 0.0))

                self.dets_tv.insert(
                    "", tk.END,
                    values=(i, status_disp, f"{cls_conf:.2f}", f"{det_conf:.2f}",
                            box[0], box[1], box[2], box[3])
                )
        except Exception:
            pass

    def _get_cn_font(self, size: int = 18):
        """获取中文字体，带缓存；找不到时回退默认字体。"""
        try:
            if not hasattr(self, '_cn_font_cache_by_size'):
                self._cn_font_cache_by_size = {}
            if not hasattr(self, '_cn_font_available'):
                self._cn_font_available = False
            if size in self._cn_font_cache_by_size:
                return self._cn_font_cache_by_size[size]
            manual_fp = os.environ.get('CN_FONT_PATH')
            candidates = [manual_fp] if manual_fp else []
            fonts_dir = os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts')
            print(fonts_dir)
            candidates.extend([
                os.path.join(fonts_dir, name) for name in [
                    'simhei.ttf', 'msyh.ttf', 'msyhbd.ttc', 'msyhbd.ttf', 'msyh.ttc',
                    'simsun.ttc', 'simsun.ttf', 'simkai.ttf', 'simfang.ttf',
                    'msjh.ttc', 'msjh.ttf', 'msjhb.ttf',
                    'SourceHanSansCN-Regular.otf', 'SourceHanSansCN-Normal.otf',
                    'Alibaba-PuHuiTi-Regular.ttf', 'NotoSansCJKsc-Regular.otf'
                ]
            ])
            for fp in candidates:
                if fp and os.path.isfile(fp):
                    try:
                        font = ImageFont.truetype(fp, size)
                        self._cn_font_cache_by_size[size] = font
                        self._cn_font_available = True
                        return font
                    except Exception:
                        continue
        except Exception:
            pass
        return ImageFont.load_default()

    def _get_cn_font_path(self) -> Optional[str]:
        """返回系统中可用的中文字体路径。"""
        manual_fp = os.environ.get('CN_FONT_PATH')
        candidates = [manual_fp] if manual_fp else []
        fonts_dir = os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts')
        candidates.extend([
            os.path.join(fonts_dir, name) for name in [
                'simhei.ttf', 'msyh.ttf', 'msyhbd.ttc', 'msyhbd.ttf', 'msyh.ttc',
                'simsun.ttc', 'simsun.ttf', 'simkai.ttf', 'simfang.ttf',
                'msjh.ttc', 'msjh.ttf', 'msjhb.ttf',
                'SourceHanSansCN-Regular.otf', 'SourceHanSansCN-Normal.otf'
            ]
        ])
        for fp in candidates:
            if fp and os.path.isfile(fp):
                return fp
        return None

    def _init_freetype(self):
        """初始化OpenCV FreeType用于中文文本渲染。"""
        self._ft2 = None
        try:
            if hasattr(cv2, 'freetype') and hasattr(cv2.freetype, 'createFreeType2'):
                ft2 = cv2.freetype.createFreeType2()
                font_path = self._get_cn_font_path()
                if font_path:
                    ft2.loadFontData(font_path, 0)
                    self._ft2 = ft2
                    self._cn_font_path = font_path
        except Exception:
            self._ft2 = None

    def _to_fallback_label(self, label_cn: str) -> str:
        """当中文字体不可用时，将中文状态替换为英文，保留后面的置信度。"""
        try:
            parts = label_cn.split(" ")
            if not parts:
                return label_cn
            emo = parts[0]
            rest = " ".join(parts[1:]) if len(parts) > 1 else ""
            if emo and emo != "-" and hasattr(self, 'condition_labels') and hasattr(self, 'condition_labels_en'):
                if emo in self.condition_labels:
                    idx = self.condition_labels.index(emo)
                    emo_en = self.condition_labels_en[idx] if 0 <= idx < len(self.condition_labels_en) else emo
                else:
                    emo_en = emo
            else:
                emo_en = emo
            return (emo_en + (" " + rest if rest else "")).strip()
        except Exception:
            return label_cn

    def _draw_text_cn_freetype(self, img: np.ndarray, text: str, org: Tuple[int, int], bg_color: Tuple[int, int, int],
                               font_height: int = 18) -> bool:
        """使用cv2.freetype绘制中文文本，带背景块和描边。返回是否成功。"""
        try:
            if not getattr(self, '_ft2', None):
                return False
            ft2 = self._ft2
            (text_w, text_h), baseline = ft2.getTextSize(text, font_height, thickness=-1)
            x, y = org
            h, w = img.shape[:2]
            bg_x1 = max(0, min(x, w - 1))
            bg_y1 = max(0, min(max(0, y - text_h - 6), h - 1))
            bg_x2 = max(bg_x1 + 1, min(x + text_w + 6, w))
            bg_y2 = max(bg_y1 + 1, min(y, h))
            cv2.rectangle(img, (bg_x1, bg_y1), (bg_x2, bg_y2), bg_color, thickness=-1)
            tx = max(0, min(x + 3, w - 1))
            ty = max(0, min(y - 4, h - 1))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ft2.putText(img, text, (max(0, min(tx + dx, w - 1)), max(0, min(ty + dy, h - 1))), font_height,
                            (0, 0, 0), thickness=2, line_type=cv2.LINE_AA, bottomLeftOrigin=False)
            ft2.putText(img, text, (tx, ty), font_height, (255, 255, 255), thickness=1, line_type=cv2.LINE_AA,
                        bottomLeftOrigin=False)
            return True
        except Exception:
            return False

    def _update_weights_display(self):
        """更新权重显示"""
        try:
            if not getattr(self, "weights_path", None):
                self.weights_label_var.set("牛脸检测: 未选择")
                return
            name = self.weights_path.name
            max_len = 22
            short = name if len(name) <= max_len else (name[:max_len - 3] + "...")
            self.weights_label_var.set(f"牛脸检测: {short}")
        except Exception:
            self.weights_label_var.set("牛脸检测: 未选择")

    def _update_condition_weights_display(self):
        """更新应激检测权重显示"""
        try:
            if not getattr(self, "condition_weights_path", None):
                self.condition_weights_label_var.set("应激检测: 未选择")
                return
            name = self.condition_weights_path.name
            max_len = 22
            short = name if len(name) <= max_len else (name[:max_len - 3] + "...")
            self.condition_weights_label_var.set(f"应激检测: {short}")
        except Exception:
            self.condition_weights_label_var.set("应激检测: 未选择")

    def on_detect_image(self):
        """检测图片"""
        if self.model is None:
            messagebox.showwarning("提示", "请先选择并加载牛脸检测模型权重！")
            return
        if self.condition_model is None:
            messagebox.showwarning("提示", "请先选择并加载应激检测模型权重！")
            return
        paths = filedialog.askopenfilenames(title="选择图片",
                                            filetypes=[("Images", "*.jpg;*.jpeg;*.png;*.bmp"), ("All Files", "*.*")])
        if not paths:
            return
        img_path = paths[0]
        bgr = cv2.imread(img_path)
        if bgr is None:
            messagebox.showerror("错误", f"无法读取图片: {img_path}")
            return
        t0 = time.perf_counter()
        try:
            yolo_res = self.model.predict(
                source=bgr,  # 直接传BGR
                conf=float(self.conf_threshold.get()),
                verbose=False
            )

        except Exception as exc:
            messagebox.showerror("错误", f"牛脸检测失败: {exc}")
            return
        annotated = bgr.copy()
        dets = []
        num = 0
        if yolo_res:
            boxes = getattr(yolo_res[0], 'boxes', None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy() if hasattr(boxes, 'conf') else None
                for i, box in enumerate(xyxy.astype(int)):
                    x1, y1, x2, y2 = box
                    face = bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                    condition = None
                    emo_conf = 0.0
                    if face.size > 0:
                        condition, emo_conf = self._analyze_condition_from_frame(face)
                        # 如果检测到应激状态，直接弹出对话窗口
                    if condition and self._is_negative_condition(condition):
                            print(f"[调试] 检测到负面状态: {condition}")
                            print(f"[调试] 触发对话窗口...")
                            self._open_talking_window(condition, face)  # 调用原有的弹窗函数

                    color = (0, 0, 255)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"{condition or '-'} {(emo_conf if condition else 0.0):.2f}"
                    try:
                        pil_img = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                        draw = ImageDraw.Draw(pil_img)
                        font = self._get_cn_font(18)
                        if not getattr(self, '_cn_font_available', False):
                            label = self._to_fallback_label(label)
                        text_w, text_h = draw.textsize(label, font=font)
                        img_w, img_h = pil_img.size
                        bg_x1 = max(0, min(x1, img_w - 1))
                        bg_y1 = max(0, min(max(0, y1 - text_h - 6), img_h - 1))
                        bg_x2 = max(bg_x1 + 1, min(x1 + text_w + 6, img_w))
                        bg_y2 = max(bg_y1 + 1, min(y1, img_h))
                        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(0, 200, 255))
                        txt_x = max(0, min(x1 + 3, img_w - 1))
                        txt_y = max(0, min(max(0, y1 - text_h - 4), img_h - 1))
                        draw.text((txt_x, txt_y), label, fill=(255, 255, 255), font=font, stroke_width=2,
                                  stroke_fill=(0, 0, 0))
                        annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                    except Exception:
                        try:
                            pil_img = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                            draw = ImageDraw.Draw(pil_img)
                            font = ImageFont.load_default()
                            label = self._to_fallback_label(label)
                            text_w, text_h = draw.textsize(label, font=font)
                            img_w, img_h = pil_img.size
                            bg_x1 = max(0, min(x1, img_w - 1))
                            bg_y1 = max(0, min(max(0, y1 - text_h - 6), img_h - 1))
                            bg_x2 = max(bg_x1 + 1, min(x1 + text_w + 6, img_w))
                            bg_y2 = max(bg_y1 + 1, min(y1, img_h))
                            draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(0, 200, 255))
                            txt_x = max(0, min(x1 + 3, img_w - 1))
                            txt_y = max(0, min(max(0, y1 - text_h - 4), img_h - 1))
                            draw.text((txt_x, txt_y), label, fill=(255, 255, 255), font=font, stroke_width=2,
                                      stroke_fill=(0, 0, 0))
                            annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                        except Exception:
                            try:
                                label_ascii = self._to_fallback_label(label)
                                label_ascii = label_ascii.encode('ascii', errors='ignore').decode('ascii')
                                (tw, th), bl = cv2.getTextSize(label_ascii, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                                bg_x1, bg_y1 = x1, max(0, y1 - th - 8)
                                bg_x2, bg_y2 = x1 + tw + 8, y1
                                cv2.rectangle(annotated, (bg_x1, bg_y1), (bg_x2, bg_y2), color, thickness=-1)
                                cv2.putText(annotated, label_ascii, (x1 + 4, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                            (255, 255, 255), 2, cv2.LINE_AA)
                            except Exception:
                                pass
                    num += 1
                    det_conf = float(confs[i]) if confs is not None else 0.0
                    cls_conf = float(emo_conf) if condition else 0.0

                    dets.append({
                        "condition": condition or "",
                        "cls_conf": cls_conf,
                        "det_conf": det_conf,
                        "box": [int(x1), int(y1), int(x2), int(y2)]
                    })
                    # 记录状态到数据库
                    if condition:
                        self.condition_recorder.record_condition(condition, emo_conf, "image", 1)
        disp_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(disp_rgb)
        max_w = self.canvas.winfo_width() or 960
        max_h = self.canvas.winfo_height() or 540
        img.thumbnail((max_w, max_h), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        self.canvas.imgtk = imgtk
        self.canvas.configure(image=imgtk)
        try:
            self.last_annotated_image = annotated.copy()
        except Exception:
            pass
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.time_info_var.set(f"用时: {elapsed_ms:.1f} ms")
        self.target_info_var.set(f"目标数: {num}")
        try:
            self.dets_tv.delete(*self.dets_tv.get_children())
            for i, d in enumerate(dets, start=1):
                x1, y1, x2, y2 = d["box"]
                emo_cn = d.get("condition", "")
                if emo_cn and hasattr(self, 'condition_labels') and hasattr(self,
                                                                            'condition_labels_en') and emo_cn in self.condition_labels:
                    idx = self.condition_labels.index(emo_cn)
                    emo_en = self.condition_labels_en[idx] if 0 <= idx < len(self.condition_labels_en) else emo_cn
                    emo_disp = f"{emo_en}（{emo_cn}）"
                else:
                    emo_disp = emo_cn
                cls_conf = float(d.get("cls_conf", 0.0))
                det_conf = float(d.get("det_conf", 0.0))
                self.dets_tv.insert("", tk.END,
                                    values=(i, emo_disp, f"{cls_conf:.2f}", f"{det_conf:.2f}", x1, y1, x2, y2))

        except Exception:
            pass

    def on_select_video_detect(self):
        """选择视频检测"""
        if self.model is None:
            messagebox.showwarning("提示", "请先选择并加载模型权重！")
            return
        paths = filedialog.askopenfilenames(title="选择视频",
                                            filetypes=[("Videos", "*.mp4;*.avi;*.mov;*.mkv"), ("All Files", "*.*")])
        if not paths:
            return
        video_path = paths[0]
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            messagebox.showerror("错误", f"无法打开视频: {video_path}")
            return
        prev_time = time.perf_counter()
        writer = None
        save_dir = self.output_dir / "videos"
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        out_path = str(save_dir / f"{base_name}_annotated.mp4")
        self.last_video_path = out_path
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t0 = time.perf_counter()
                try:
                    yolo_res = self.model.predict(
                        source=frame,  # 直接传BGR
                        conf=float(self.conf_threshold.get()),
                        verbose=False
                    )

                except Exception as exc:
                    print(f"[错误] 视频牛脸检测失败: {exc}")
                    yolo_res = []
                annotated = frame.copy()
                dets = []
                num = 0
                if yolo_res:
                    boxes = getattr(yolo_res[0], 'boxes', None)
                    if boxes is not None and len(boxes) > 0:
                        xyxy = boxes.xyxy.cpu().numpy().astype(int)

                        # 检测置信度（YOLO detect 的框置信度）
                        det_confs = boxes.conf.cpu().numpy() if hasattr(boxes,
                                                                        "conf") and boxes.conf is not None else None

                        for j, box in enumerate(xyxy):
                            x1, y1, x2, y2 = box

                            # 保证 det_conf 一定存在
                            det_conf = float(det_confs[j]) if det_confs is not None and j < len(det_confs) else 0.0

                            face = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]

                            condition = ""
                            cls_conf = 0.0

                            if face.size > 0:
                                # 兼容你的函数返回：可能是 "应激" / "正常"，也可能是 (label, conf)
                                try:
                                    ret = self._analyze_condition_from_frame(face)
                                    if isinstance(ret, tuple) and len(ret) >= 2:
                                        condition = ret[0] or ""
                                        cls_conf = float(ret[1] or 0.0)
                                    else:
                                        condition = ret or ""
                                        cls_conf = 0.0
                                except Exception:
                                    condition = ""
                                    cls_conf = 0.0

                            # 如果检测到应激状态，弹出对话窗口（用 after 保证在主线程执行）
                            if condition and self._is_negative_condition(condition):
                                print(f"[调试] 检测到负面状态: {condition}")
                                print(f"[调试] 触发对话窗口...")
                                try:
                                    self.root.after(0, self._open_talking_window, condition, face)
                                except Exception:
                                    pass

                            # 画框
                            color = (0, 0, 255)
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                            label = f"{condition or '-'} {cls_conf:.2f} | det {det_conf:.2f}"

                            # 你原来的画字逻辑保持不变（下面你那一大段 try/except 画中文字体的代码继续用）
                            # ... 你的文字绘制代码 ...

                            num += 1
                            dets.append({
                                "condition": condition,
                                "cls_conf": float(cls_conf),  # 分类置信度
                                "det_conf": float(det_conf),  # 检测置信度
                                "box": [int(x1), int(y1), int(x2), int(y2)]  # 真实box
                            })

                            # 记录状态到数据库
                            if condition:
                                try:
                                    self.condition_recorder.record_condition(condition, cls_conf, "video", 1)
                                except Exception:
                                    pass
                t1 = time.perf_counter()
                dt = t1 - prev_time
                prev_time = t1
                inst_fps = 1.0 / max(dt, 1e-6)
                disp_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(disp_rgb)
                max_w = self.canvas.winfo_width() or 960
                max_h = self.canvas.winfo_height() or 540
                img.thumbnail((max_w, max_h), Image.LANCZOS)
                imgtk = ImageTk.PhotoImage(image=img)
                self.canvas.imgtk = imgtk
                self.canvas.configure(image=imgtk)
                try:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        src_fps = cap.get(cv2.CAP_PROP_FPS)
                        fps = src_fps if src_fps and src_fps > 1 else 25.0
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
                        if not writer or not writer.isOpened():
                            try:
                                if writer:
                                    writer.release()
                            except Exception:
                                pass
                            out_path_avi = str(save_dir / f"{base_name}_annotated.avi")
                            fourcc2 = cv2.VideoWriter_fourcc(*"XVID")
                            writer = cv2.VideoWriter(out_path_avi, fourcc2, fps, (w, h))
                            if writer and writer.isOpened():
                                self.last_video_path = out_path_avi
                    if writer and writer.isOpened():
                        writer.write(annotated)
                except Exception as _e:
                    pass
                elapsed_ms = (t1 - t0) * 1000.0
                self.current_fps.set(f"FPS: {inst_fps:.1f}")
                self.time_info_var.set(f"用时: {elapsed_ms:.1f} ms")
                self.target_info_var.set(f"目标数: {num}")
                try:
                    self.dets_tv.delete(*self.dets_tv.get_children())
                    for i, d in enumerate(dets, start=1):
                        x1, y1, x2, y2 = d["box"]
                        emo_cn = d.get("condition", "")
                        if emo_cn and hasattr(self, 'condition_labels') and hasattr(self,
                                                                                    'condition_labels_en') and emo_cn in self.condition_labels:
                            idx = self.condition_labels.index(emo_cn)
                            emo_en = self.condition_labels_en[idx] if 0 <= idx < len(
                                self.condition_labels_en) else emo_cn
                            emo_disp = f"{emo_en}（{emo_cn}）"
                        else:
                            emo_disp = emo_cn
                        cls_conf = float(d.get("cls_conf", d.get("conf", 0.0)))
                        det_conf = float(d.get("det_conf", 0.0))

                        self.dets_tv.insert("", tk.END, values=(
                            i, emo_disp, f"{cls_conf:.2f}", f"{det_conf:.2f}", x1, y1, x2, y2
                        ))


                except Exception:
                    pass
                self.root.update_idletasks()
                self.root.update()
        finally:
            try:
                cap.release()
            except Exception:
                pass
            try:
                if writer is not None:
                    writer.release()
            except Exception:
                pass


def main():
    """主函数"""
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        elif "clam" in style.theme_names():
            style.theme_use("clam")
    except Exception:
        pass
    app = FaceDetectionApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.on_stop_camera(), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()
