"""Build the 12-slide 16:9 Executive Defense Presentation (DeePMD_Arch_Opt_Defense.pptx)
using python-pptx with real 300-DPI figures, quantitative tables, and speaker notes.
"""
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

DOCS = Path("/mnt/d/cxdownload/计组/课程项目/deepmd-kit-docs")
FIGS = DOCS / "figures"
SLIDES_DIR = DOCS / "slides"
SLIDES_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive Academic Palette (SCU Navy + Teal + Orange + Clean Light)
NAVY = RGBColor(0x0F, 0x23, 0x42)
BLUE = RGBColor(0x1B, 0x36, 0x5D)
ACCENT = RGBColor(0x2B, 0x6C, 0xB0)
TEAL = RGBColor(0x0D, 0x94, 0x88)
ORANGE = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xDC, 0x26, 0x26)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)
BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)

FONT_CN = "Microsoft YaHei"
FONT_MONO = "Consolas"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_header(slide, section_tag: str, title: str, page_num: int, total_pages: int = 12):
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Accent teal strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.05))
    strip.fill.solid()
    strip.fill.fore_color.rgb = TEAL
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.10), Inches(10.8), Inches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = section_tag
    r0.font.name = FONT_CN
    r0.font.size = Pt(10.5)
    r0.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)
    r0.font.bold = True

    p1 = tf.add_paragraph()
    r1 = p1.add_run()
    r1.text = title
    r1.font.name = FONT_CN
    r1.font.size = Pt(21)
    r1.font.color.rgb = WHITE
    r1.font.bold = True

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.13), Inches(12.33), Inches(0.3))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = f"四川大学网络空间安全学院 · 计算机组成与体系结构课程设计 · DeePMD-kit v3 异构微架构性能优化    |    {page_num} / {total_pages}"
    fr.font.name = FONT_CN
    fr.font.size = Pt(9.5)
    fr.font.color.rgb = MUTED
    fp.alignment = PP_ALIGN.RIGHT


def add_card(slide, left, top, width, height, title, bullets, accent=TEAL, bg=LIGHT_BG, title_size=13.5, body_size=11.2):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = bg
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)

    # Left vertical accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.08), Inches(0.08), Inches(height - 0.16))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.10), Inches(width - 0.28), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_CN
    r.font.size = Pt(title_size)
    r.font.bold = True
    r.font.color.rgb = NAVY

    for b in bullets:
        bp = tf.add_paragraph()
        bp.space_before = Pt(4)
        br = bp.add_run()
        br.text = f"• {b}"
        br.font.name = FONT_CN
        br.font.size = Pt(body_size)
        br.font.color.rgb = DARK


def add_kpi(slide, left, top, width, height, val, label, accent=TEAL):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.06
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = BORDER
    box.line.width = Pt(1.0)

    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = accent
    top_bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.08), Inches(top + 0.16), Inches(width - 0.16), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    r0 = p0.add_run()
    r0.text = val
    r0.font.name = FONT_CN
    r0.font.size = Pt(24)
    r0.font.bold = True
    r0.font.color.rgb = NAVY

    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    p1.space_before = Pt(4)
    r1 = p1.add_run()
    r1.text = label
    r1.font.name = FONT_CN
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = MUTED


def add_styled_table(slide, left, top, width, height, headers, rows, font_size=10.5, hl_rows=None):
    hl_rows = set(hl_rows or [])
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = h
        r.font.name = FONT_CN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT

    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            if ri in hl_rows:
                cell.fill.fore_color.rgb = RGBColor(0xEC, 0xFD, 0xF5)
            elif ri % 2 == 1:
                cell.fill.fore_color.rgb = LIGHT_BG
            else:
                cell.fill.fore_color.rgb = WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_CN
            r.font.size = Pt(font_size)
            r.font.bold = (ri in hl_rows or ci == 0)
            r.font.color.rgb = RGBColor(0x06, 0x5F, 0x46) if ri in hl_rows else DARK
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
    return tbl_shape


def set_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


# ==================== SLIDE 1: COVER ====================
s1 = prs.slides.add_slide(BLANK)
bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(4.25))
bg1.fill.solid()
bg1.fill.fore_color.rgb = NAVY
bg1.line.fill.background()

accent_line = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(4.25), Inches(13.333), Inches(0.08))
accent_line.fill.solid()
accent_line.fill.fore_color.rgb = TEAL
accent_line.line.fill.background()

tb = s1.shapes.add_textbox(Inches(0.75), Inches(0.60), Inches(11.8), Inches(3.3))
tf = tb.text_frame
tf.word_wrap = True
p0 = tf.paragraphs[0]
r0 = p0.add_run()
r0.text = "四川大学 · 网络空间安全学院 · 计算机组成与体系结构课程设计答辩"
r0.font.name = FONT_CN
r0.font.size = Pt(14)
r0.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)
r0.font.bold = True

p1 = tf.add_paragraph()
p1.space_before = Pt(14)
r1 = p1.add_run()
r1.text = "面向现代异构微架构的机器学习势能面\nDeePMD-kit v3 深度性能优化与体系结构分析"
r1.font.name = FONT_CN
r1.font.size = Pt(31)
r1.font.bold = True
r1.font.color.rgb = WHITE

p2 = tf.add_paragraph()
p2.space_before = Pt(14)
r2 = p2.add_run()
r2.text = "选题 (5): deepmodeling/deepmd-kit @ 9ae748f2   |   Ryzen 9 7945HX (Zen 4) + RTX 4060 (sm_89)   |   1 人独立完成"
r2.font.name = FONT_CN
r2.font.size = Pt(13)
r2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

add_kpi(s1, 0.75, 4.65, 2.75, 1.45, "592.1×", "端到端单原子提速\n(CPU 1核 → GPU 12k 峰值)", NAVY)
add_kpi(s1, 3.78, 4.65, 2.75, 1.45, "287.7 kat/s", "RTX 4060 峰值吞吐\n(3.476 μs/at, 723 MB)", TEAL)
add_kpi(s1, 6.81, 4.65, 2.75, 1.45, "18.53×", "5.2k 原子显存墙突破\n(5,980 → 322.7 MB)", ACCENT)
add_kpi(s1, 9.84, 4.65, 2.75, 1.45, "3 个上游 PR", "独立零冲突优化分支\n(222+ 测试零回归)", ORANGE)

ft1 = s1.shapes.add_textbox(Inches(0.75), Inches(6.45), Inches(11.8), Inches(0.6))
fp1 = ft1.text_frame.paragraphs[0]
fr1 = fp1.add_run()
fr1.text = "核心仓库: deepmd-kit (3 独立 PR 分支 + course-project 复现分支)   |   资料仓库: deepmd-kit-docs (全量实测日志、图表、报告)   |   2026 年 12 月"
fr1.font.name = FONT_CN
fr1.font.size = Pt(11)
fr1.font.color.rgb = MUTED
set_notes(s1, "各位老师好！今天汇报我的《计算机组成与体系结构》课程设计：面向现代异构微架构的 DeePMD-kit v3 深度性能优化与体系结构分析。全部实验基于真实硬件实测与零回归验证。")


# ==================== SLIDE 2: BACKGROUND & METHODOLOGY ====================
s2 = prs.slides.add_slide(BLANK)
add_header(s2, "01 · 项目背景与方法学", "为什么选择 DeePMD-kit v3？全链路覆盖现代体系结构核心命题", 2)

add_card(s2, 0.55, 1.25, 6.0, 2.7, "选题调研与目标定位（20 候选方向横向筛选）", [
    "Gordon Bell 奖科学计算基础设施：机器学习势能面 (MLIP) 驱动分子动力学。",
    "v3 全栈异构计算链条：邻域表 (内存墙) → 多项式制表 (SIMD/寄存器/L2) → 拟合 MLP (FP64/FP32/TF32 GEMM) → 自动微分力/维里 (Scatter)。",
    "开源活跃度极高：LGPL-3.0 无 CLA，核心维护者高频合入带基准的 perf PR；已检索全部 82 个 Open PR 确认三大优化切入点零冲突。",
], ACCENT, BLUE_BG)

add_card(s2, 6.78, 1.25, 6.0, 2.7, "严格统一基线与可复现实验协议", [
    "锁定单一上游基线：deepmodeling/deepmd-kit @ 9ae748f2 (v3.2.2.dev20)。",
    "统一物理体系：官方液态水 AIMD (examples/water/data)，1,500 步训练 FP64 / Mixed / FP32 / .pt2，data_3 (40 帧) 评估物理精度。",
    "统计与门禁：3–5 轮热身 + 8–40 次中位数与 P95；5 套 C++ GoogleTest + 222 项 Python pytest + 7 位有效数字精度零回归门禁。",
], TEAL, TEAL_BG)

add_styled_table(
    s2, 0.55, 4.20, 12.23, 2.65,
    ["优化层级", "对应体系结构核心概念", "目标代码位置", "代表性实测收益"],
    [
        ["Stage 0 硬件标定", "双平台 Roofline、L1/L2/L3/DRAM/VRAM 悬崖", "自编 C++/PyTorch 标定套件", "揭示 4.34× FP64 倒挂与 42.5× DRAM 悬崖"],
        ["Opt1 内存墙消除", "时空复杂度、显存墙、L2 驻留局部性", "4 后端 utils/nlist.py", "5.2k 原子 20.41× 加速、17.8× 省显存"],
        ["Opt2 核函数微架构", "CPU SIMD/First-Touch、GPU 寄存器/分支/Warp", "tabulate.cc & gpu/tabulate.cu", "CPU 2.86×、CUDA FP64 1.62× (28/28 零回退)"],
        ["Opt3 数据去重压缩", "稀疏图冗余表达、63-bit Radix Sort、缓存行污染", "vesin_neighbor_list.py", "8.2×–17.2× 幽灵压缩、.pt2 直接加速 6.98×"],
    ],
    font_size=10.5, hl_rows=[1, 2, 3],
)
set_notes(s2, "我们从 20 个选题中筛选出最契合体系结构深度剖析且上游社区高度活跃的 deepmd-kit，并建立了严格统一基线、实测日志与零回归测试门禁。")


# ==================== SLIDE 3: DUAL ROOFLINE ====================
s3 = prs.slides.add_slide(BLANK)
add_header(s3, "02 · Stage 0 硬件标定", "异构双平台实测 Roofline：揭示 4.34× FP64 倒挂与 42.5× 带宽悬崖", 3)
s3.shapes.add_picture(str(FIGS / "fig01_dual_roofline.png"), Inches(0.45), Inches(1.12), width=Inches(12.43))

add_card(s3, 0.45, 5.90, 3.98, 1.15, "① 消费级 1:64 FP64 倒挂", [
    "RTX 4060 FP64 仅 222.7 GFLOP/s，反比同机 16 核 CPU (966.6) 慢 4.34×！",
], RED, RED_BG, title_size=11.5, body_size=10.0)

add_card(s3, 4.67, 5.90, 3.98, 1.15, "② CPU 42.5× 内存带宽悬崖", [
    "Zen 4 L2 1,009 GB/s → 单通道 DDR5 23.7 GB/s (4 核饱和)，超 L3 即崩。",
], BLUE, BLUE_BG, title_size=11.5, body_size=10.0)

add_card(s3, 8.89, 5.90, 3.98, 1.15, "③ GPU 32 MiB L2 5.0× 边界", [
    "24 MiB 处 1,000 GB/s → 36 MiB 骤降至 199 GB/s；指导 s=0.01 表驻留 L2。",
], TEAL, TEAL_BG, title_size=11.5, body_size=10.0)
set_notes(s3, "图 1 展示了实测双平台存储悬崖与 Roofline。最核心的发现是 RTX 4060 因 1:64 FP64 配比，FP64 算力反被本机 Zen 4 CPU 反超 4.34 倍，脊点仅 1.05 FLOP/B。")


# ==================== SLIDE 4: CPU SCALING & SIMD ====================
s4 = prs.slides.add_slide(BLANK)
add_header(s4, "03 · 第 8 讲微架构实证", "CPU 双 CCD 亲和性、SMT 争用与 Zen 4 SIMD 向量化消融", 4)
s4.shapes.add_picture(str(FIGS / "fig02_cpu_scaling_affinity.png"), Inches(0.45), Inches(1.12), width=Inches(12.43))

add_card(s4, 0.45, 5.90, 6.1, 1.15, "教科书级双 CCD + SMT 体系结构现象 (1,536 原子)", [
    "8 核单 CCD (32 MiB L3) 达峰值；16 核跨 CCD 退化，32 线程 SMT 争用 L1d/L2 退化 -29.7%；close 优于 spread +4.8%~5.8%；Opt1+2+3 实现纯 CPU 端到端 13.17× 加速 (608.3→46.2 ms)！",
], TEAL, TEAL_BG, title_size=11.5, body_size=9.8)

add_card(s4, 6.75, 5.90, 6.13, 1.15, "编译器标志为何救不了上游代码？(16 核 ISA 消融)", [
    "上游 Stride-6 AoS 阻塞自动向量化：加 -march=native 仅提速 1.19×；Opt2 SoA 分块将 FP64 推至 2.70×、FP32 推至 2.86× (前向 3.51×)，AVX-512 持平 AVX2 印证 Zen 4 双泵 256-bit 管道。",
], ACCENT, BLUE_BG, title_size=11.5, body_size=9.8)
set_notes(s4, "图 2 紧密呼应课程第 8 讲多核一致性与 SMT：8 核单 CCD 是峰值，close 绑核始终优于 spread；右侧 ISA 消融证明只有源码级重构为 SoA 分块才能真正释放 AVX2/AVX-512 向量性能。")


# ==================== SLIDE 5: BOTTLENECK DIAGNOSIS ====================
s5 = prs.slides.add_slide(BLANK)
add_header(s5, "04 · 源码审计与热点定位", "三大真实上游性能缺陷全景（全部 82 个在途 PR 中零重叠）", 5)

add_card(s5, 0.55, 1.30, 3.88, 5.45, "缺陷 1 · 内存墙显存炸弹 (Opt1)", [
    "位置：4 后端 utils/nlist.py → nlist_distinguish_types",
    "根因：tile(atype[:,None,:], [1,nloc,1]) 物化 O(Nloc·Nall) 中间张量。",
    "5,184 原子单步拷贝 5.92 GB！torch.profiler 显示 aten::copy_ 占 418 ms (95.6% 总耗时)。",
    "12,288 原子需 27.3 GB 直接触发 CUDA OOM；CPU 端单步 760 MB 彻底击穿 23.7 GB/s 单通道 DDR5。",
    "解法：重构为 O(Nloc·Nnei) 2D 展平 gather，访存直降 1,084×。",
], RED, RED_BG, title_size=13.0, body_size=10.8)

add_card(s5, 4.72, 1.30, 3.88, 5.45, "缺陷 2 · 核函数微架构低效 (Opt2)", [
    "位置：source/lib/src/tabulate.cc & gpu/tabulate.cu",
    "根因 A (PR #5601 遗留)：前向无条件计算 polynomial5_grad，导致 GPU FP64 前向 (56.0 ms) 竟比反向 (54.2 ms) 更慢！",
    "根因 B (CPU)：全表串行 memset + 跨步 6 AoS 阻塞向量化，FP32≈FP64 (1.03×)。",
    "根因 C (GPU 反向)：分离求值需 14 FP ops + 运行时 enable_se_atten 分支 + 单线程 90 步串行找 breakpoint。",
    "解法：CPU SoA 分块 + GPU Horner-Briot-Ruffini (9 FMA) + 无分支内循环。",
], ORANGE, AMBER_BG, title_size=13.0, body_size=10.8)

add_card(s5, 8.89, 1.30, 3.88, 5.45, "缺陷 3 · 17× 幽灵原子膨胀 (Opt3)", [
    "位置：pt_expt/utils/vesin_neighbor_list.py → _build_single",
    "根因：按周期边 (i, j, S) 逐条创建重复幽灵原子，而非按唯一镜像 (j, S) 去重。",
    "5,184 原子产生 144,508 个幽灵（唯一仅 9,598，膨胀 15.06×）。",
    "24,000 原子产生 421,996 个幽灵（唯一仅 24,494，膨胀 17.23×）。",
    "解法：63-bit 位打包 1D Radix Sort 去重，保持力/维里自动微分数学等价。",
], TEAL, TEAL_BG, title_size=13.0, body_size=10.8)
set_notes(s5, "结合 Roofline 与 torch.profiler，我们在上游源码中精准挖出了三个正交、高价值、尚未被任何 PR 认领的性能缺陷，分别对应内存复杂度墙、核心算子微架构和稀疏图冗余表达。")


# ==================== SLIDE 6: OPT1 DETAIL ====================
s6 = prs.slides.add_slide(BLANK)
add_header(s6, "05 · 优化分支 1 (PR #1 · 最高合入优先级)", "Opt1：四后端 O(Nloc·Nnei) 展平 Gather 消除 5.92 GB 显存炸弹", 6)

# Code diff box
code_box = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.25), Inches(12.23), Inches(2.05))
code_box.adjustments[0] = 0.04
code_box.fill.solid()
code_box.fill.fore_color.rgb = RGBColor(0x0F, 0x17, 0x2A)
code_box.line.fill.background()

ctb = s6.shapes.add_textbox(Inches(0.75), Inches(1.38), Inches(11.8), Inches(1.8))
ctf = ctb.text_frame
ctf.word_wrap = True
code_lines = [
    ("# deepmd/{pt, dpmodel, pd, jax}/utils/nlist.py  —  同步修复全部 4 个后端并保持 torch.jit.script 兼容", RGBColor(0x94, 0xA3, 0xB8)),
    ("- tmp_atype = torch.tile(atype.unsqueeze(1), [1, nloc, 1])      # 5,184 原子: 5184 × 149,692 × 8B = 5.92 GB!", RGBColor(0xFC, 0xA5, 0xA5)),
    ("- tmp_atype = torch.gather(tmp_atype, 2, nlist_mask)", RGBColor(0xFC, 0xA5, 0xA5)),
    ("+ tmp_atype = torch.gather(atype, 1, nlist_mask.reshape(nframes, nloc * nnei)).reshape(nframes, nloc, nnei)", RGBColor(0x86, 0xEF, 0xAC)),
    ("# 仅分配 5184 × 138 × 8B = 5.7 MB (降低 1,084×，整帧完整驻留 RTX 4060 32 MiB L2 Cache!)", RGBColor(0x93, 0xC5, 0xFD)),
]
for idx, (txt, col) in enumerate(code_lines):
    p = ctf.paragraphs[0] if idx == 0 else ctf.add_paragraph()
    p.space_before = Pt(3)
    r = p.add_run()
    r.text = txt
    r.font.name = FONT_MONO
    r.font.size = Pt(11.0)
    r.font.color.rgb = col

add_styled_table(
    s6, 0.55, 3.55, 12.23, 2.55,
    ["水超胞规模 (nloc)", "上游延迟 (FP32 压缩)", "Opt1 延迟", "端到端提速", "上游峰值显存", "Opt1 峰值显存", "显存降幅"],
    [
        ["1,536 原子", "19.78 ms", "11.04 ms", "1.79×", "763.7 MB", "123.8 MB", "6.17×"],
        ["5,184 原子", "434.98 ms", "21.31 ms", "20.41×", "5,980.0 MB", "336.2 MB", "17.79×"],
        ["12,288 原子", "CUDA OOM", "43.71 ms", "解锁运行!", ">8,192 MB (OOM)", "747.5 MB", "突破 8 GB 墙"],
        ["24,000 原子", "CUDA OOM", "94.59 ms", "解锁运行!", ">8,192 MB (OOM)", "1,414.5 MB", "仅占 17% 显存"],
    ],
    font_size=11.0, hl_rows=[1, 2, 3],
)

add_card(s6, 0.55, 6.28, 12.23, 0.72, "验证完备性：23/23 单元测试全绿（含 nall=200,000 防 OOM 回归与 TorchScript），ruff 零告警，核心改动仅 ~10 行×4 后端！", [], TEAL, TEAL_BG, title_size=11.5)
set_notes(s6, "Opt1 用极简优雅的 2D 展平 gather 取代了 3D tile，在 5,184 原子单点就获得 20.41 倍加速和 17.8 倍显存降低，并直接把 8 GB 显卡可承载规模推至 24,000 原子，是最容易快速合入上游的 PR。")


# ==================== SLIDE 7: OPT2 DETAIL ====================
s7 = prs.slides.add_slide(BLANK)
add_header(s7, "06 · 优化分支 2 (PR #3 · C++/CUDA 核函数深度优化)", "Opt2：CPU SIMD 分块与 GPU Horner-Briot-Ruffini 联合求值 (28/28 零回退)", 7)
s7.shapes.add_picture(str(FIGS / "fig03_kernel_opt2_ablation.png"), Inches(0.42), Inches(1.12), width=Inches(8.55))

add_card(s7, 9.10, 1.15, 3.80, 2.75, "CPU tabulate.cc 微架构优化", [
    "OpenMP 首触并行清零 (First-Touch)，消除跨 CCD 串行写。",
    "V=4/8 64B 对齐 SoA 寄存器分块 + #pragma omp simd。",
    "GoogleTest 捕获 2-ULP 尾部差分陷阱 → 分离罕见外推至精确 Horner，域内保持纯 SIMD。",
    "便携 SSE2 2.52×，AVX2/512 2.86×！",
], BLUE, BLUE_BG, title_size=12.0, body_size=10.0)

add_card(s7, 9.10, 4.05, 3.80, 2.95, "GPU tabulate.cu v1→v2→v3 演进", [
    "前向零外推一致分支：省 8 FP64 ops → 1.62×。",
    "v1 幂次提升 (+16 regs) 致寄存器溢出、反向退化 0.90×。",
    "v2 Horner-Briot-Ruffini (9 FMA vs 14 ops) + 模板 ENABLE_SE_ATTEN：ptxas 实测省 8–24 regs → 1.23×！",
    "v3 零分支内循环 __ldg + Warp __ballot_sync → FP64 1.28× / FP32 1.24×，28/28 全绿！",
], RED, RED_BG, title_size=12.0, body_size=10.0)
set_notes(s7, "Opt2 体现了最扎实的微架构工程迭代：CPU 端借 GoogleTest 发现 2-ULP 外推精度陷阱；GPU 端借 ptxas -v 诊断 v1 寄存器压力回退，改用 Horner-Briot-Ruffini 9-FMA 联合求值与无分支内循环，最终 28/28 核函数全提速、零回退。")


# ==================== SLIDE 8: OPT3 DETAIL ====================
s8 = prs.slides.add_slide(BLANK)
add_header(s8, "07 · 优化分支 3 (PR #2 · 稀疏图数据压缩)", "Opt3：VesinNeighborList 63-bit 位打包周期幽灵去重（最高 17.2× 压缩）", 8)

add_card(s8, 0.55, 1.22, 6.0, 2.55, "63-bit 无符号位打包 1D Radix Sort 算法", [
    "将周期边目标镜像 (j, sx, sy, sz) 压缩至单个 63-bit 正整数键：[33-bit j | 10-bit sx+512 | 10-bit sy+512 | 10-bit sz+512]。",
    "触发 CUDA CUB 1D Radix Sort torch.unique（比 2D 字典序快 5–10×），4 条位运算直接解码，零 scatter 开销。",
    "安全回退：平移量 ≥ 512 自动切至 2D unique；严格保留 positions/box 梯度图，力与原子维里数学严格等价。",
], TEAL, TEAL_BG, title_size=12.5, body_size=10.5)

add_card(s8, 6.78, 1.22, 6.0, 2.55, "对未改动上游 AOTInductor .pt2 的立竿见影收益", [
    "上游 .pt2 固化了旧图，但外部调用 VesinNeighborList。",
    "仅开启 Opt3 去重后，5,184 原子上游 .pt2 耗时从 460.75 ms 降至 66.04 ms (6.98× 加速)，显存由 6,000 MB 降至 2,546 MB！",
    "12,288 原子上游 .pt2 从 CUDA OOM 解锁至 349.52 ms 正常运行。",
    "全套 134/134 邻居表与 9 类模型单测（含原子维里）100% 通过！",
], ACCENT, BLUE_BG, title_size=12.5, body_size=10.5)

add_styled_table(
    s8, 0.55, 4.02, 12.23, 2.85,
    ["超胞原子数 (nloc)", "上游重复幽灵边数", "Opt3 唯一幽灵数", "幽灵压缩比", "总扩展原子 nall 降幅", "build 耗时 (CUDA)", "上游 .pt2 端到端变化"],
    [
        ["192 原子", "12,294", "1,505", "8.17×", "12,486 → 1,697 (7.36×)", "3.38 ms", "12.31 ms / 116 MB"],
        ["1,536 原子", "60,274", "4,703", "12.82×", "61,810 → 6,239 (9.91×)", "3.90 ms", "31.2 → 23.81 ms"],
        ["5,184 原子", "144,508", "9,598", "15.06×", "149,692 → 14,782 (10.13×)", "4.75 ms", "460.8 → 66.04 ms (6.98×)"],
        ["12,288 原子", "265,082", "16,195", "16.37×", "277,370 → 28,483 (9.74×)", "7.87 ms", "OOM → 349.52 ms (解锁)"],
        ["24,000 原子", "421,996", "24,494", "17.23×", "445,996 → 48,494 (9.20×)", "15.58 ms", "OOM (需融合制表算子)"],
    ],
    font_size=10.3, hl_rows=[2, 3, 4],
)
set_notes(s8, "Opt3 通过 63-bit 位打包把 2D 去重转化为 CUDA 1D Radix Sort，24k 原子下实现 17.23 倍幽灵压缩，并让未改动的上游 .pt2 模型直接加速 6.98 倍。")


# ==================== SLIDE 9: SUPERCELL SCALING ====================
s9 = prs.slides.add_slide(BLANK)
add_header(s9, "08 · 合并端到端评测 (course-project)", "192 → 24,000 原子超胞扩展：彻底击穿 8 GB 显存墙", 9)
s9.shapes.add_picture(str(FIGS / "fig04_supercell_scaling_vram.png"), Inches(0.45), Inches(1.12), width=Inches(12.43))

add_card(s9, 0.45, 5.90, 4.0, 1.15, "FP64 无损精确模式", [
    "5.2k 原子 629.8→202.7 ms (3.11×)、显存省 10.65×；24k 原子仅占 2.43 GB！",
], BLUE, BLUE_BG, title_size=11.5, body_size=9.8)

add_card(s9, 4.67, 5.90, 4.0, 1.15, "FP32 + TF32 峰值模式", [
    "12.3k 原子 42.72 ms (287.7 kat/s, 723 MB)；24k 原子 91.65 ms (1.38 GB)！",
], TEAL, TEAL_BG, title_size=11.5, body_size=9.8)

add_card(s9, 8.89, 5.90, 4.0, 1.15, "架构对比: .pt2 vs 定制融合核", [
    "192 原子 .pt2 省发射开销；5k+ 定制融合核省 7.9× 显存且快 3.45×！",
], ORANGE, AMBER_BG, title_size=11.5, body_size=9.8)
set_notes(s9, "图 4 呈现三分支合并后的大超胞扩展表现：原生 O(N²) 邻域表在 5k 即 OOM，上游 vesin 在 12k 即 OOM；而我们的三层协同方案让 24,000 原子仅用 1.38 GB 显存就能以 261.9 kat/s 流畅推理。")


# ==================== SLIDE 10: OPTIMIZATION LADDER & PROFILER ====================
s10 = prs.slides.add_slide(BLANK)
add_header(s10, "09 · 全链路性能归因", "六阶段软硬件协同优化阶梯（592.1×）与 Profiler 热点坍缩验证", 10)
s10.shapes.add_picture(str(FIGS / "fig05_optimization_ladder_profiler.png"), Inches(0.45), Inches(1.12), width=Inches(12.43))

add_card(s10, 0.45, 5.90, 6.1, 1.15, "软硬件协同阶梯（统一基准：单原子延迟 μs/atom）", [
    "S0 CPU 1核 FP64 (2,058 μs/at) → S1 CPU 8核 (5.2×) → S4 纯 CPU+Opt (68.4×) → S5 GPU IEEE FP32 (547.6×) → S6 GPU TF32 峰值 (3.476 μs/at, 592.1×)！",
], NAVY, BLUE_BG, title_size=11.5, body_size=9.8)

add_card(s10, 6.75, 5.90, 6.13, 1.15, "torch.profiler 算子级归因闭合（5,184 原子）", [
    "aten::copy_ 从 418.30 ms 坍缩 161.2× 至 2.59 ms；端到端从 437.40 ms 降至 21.77 ms (TF32 下 19.13 ms, 22.74×)；热点已健康回落至 GEMM 与 tabulate。",
], TEAL, TEAL_BG, title_size=11.5, body_size=9.8)
set_notes(s10, "图 5 用统一的单原子延迟指标串联六阶段优化阶梯，总提速达 592.1 倍；右侧 torch.profiler 验证了最大瓶颈 aten::copy_ 坍缩 161 倍，实现理论预测与实测剖析的完美闭环。")


# ==================== SLIDE 11: ACCURACY & VERIFICATION ====================
s11 = prs.slides.add_slide(BLANK)
add_header(s11, "10 · 物理精度与零回归验证", "精度–性能帕累托前沿、L2 步长匹配与 227 项自动化测试全覆盖", 11)
s11.shapes.add_picture(str(FIGS / "fig06_precision_accuracy_pareto.png"), Inches(0.45), Inches(1.12), width=Inches(12.43))

add_card(s11, 0.45, 5.90, 4.0, 1.15, "dp --pt test 7 位有效数字一致", [
    "FP64 Energy 3.231642 meV/at、Force 0.2672358 eV/Å，与基线零偏差！",
], BLUE, BLUE_BG, title_size=11.5, body_size=9.8)

add_card(s11, 4.67, 5.90, 4.0, 1.15, "1,536 原子张量级零回归", [
    "FP64 |ΔE/at|=0.00, max|ΔF|=1.33e-15；FP32 max|ΔF|=9.54e-07。",
], TEAL, TEAL_BG, title_size=11.5, body_size=9.8)

add_card(s11, 8.89, 5.90, 4.0, 1.15, "C++ & Python 测试门禁全绿", [
    "5 套 C++ GoogleTest (CPU+CUDA) + 222 项 pytest + ruff 0 错误。",
], ORANGE, AMBER_BG, title_size=11.5, body_size=9.8)
set_notes(s11, "科学计算必须守住精度底线。图 6 展示了完整的精度-吞吐帕累托前沿与 s=0.01 表驻留 32 MiB L2 的甜点，且全套 C++/Python 测试 100% 通过，FP64 误差与基线完全一致至 7 位有效数字。")


# ==================== SLIDE 12: PR CONTRIBUTIONS & SUMMARY ====================
s12 = prs.slides.add_slide(BLANK)
add_header(s12, "11 · 上游开源贡献与总结", "三项独立 PR 准备就绪、双仓库一键复现与后续展望", 12)

add_styled_table(
    s12, 0.55, 1.25, 12.23, 2.35,
    ["PR 优先级与分支名", "提交哈希", "改动范围与规范", "实测核心收益", "测试覆盖"],
    [
        ["PR #1: perf/nlist-distinguish-types-gather", "c760a10a", "4 后端 ~10 行 + 2 测试文件 (ruff 0)", "20.41× 加速 / 17.8× 省显存 / 解锁 24k", "23/23 pytest 全绿"],
        ["PR #2: perf/vesin-deduplicate-ghosts", "05f6c043", "1 核心文件 + 3 新单测 (ruff 0)", "17.23× 幽灵压缩 / .pt2 加速 6.98×", "134/134 pytest 全绿"],
        ["PR #3: perf/tabulate-cpu-gpu-kernels", "9530d8cb", "tabulate.cc & gpu/tabulate.cu", "CPU 2.86× / CUDA FP64 1.62× (28/28)", "5 套 GTest + 65 pytest"],
    ],
    font_size=10.3, hl_rows=[0, 1, 2],
)

add_card(s12, 0.55, 3.88, 5.95, 2.95, "双仓库工程合规与一键复现（严格遵循提交要求）", [
    "核心 Fork 仓库 deepmd-kit：3 独立 Conventional Commits 分支 + course-project 汇总分支，内置 course_project/{README.md, run_tests.sh, reproduce.sh}。",
    "资料仓库 deepmd-kit-docs：完整选题调研、架构分析、数据溯源 SOURCES.md (LGPL-3.0)、全套实验脚本与原始 JSON/TXT 日志、6 张 300-DPI 图表、报告 PDF 与本 PPT。",
    "零打包邮件提交，全程 Git 清晰可追溯。",
], BLUE, BLUE_BG, title_size=12.5, body_size=10.5)

add_card(s12, 6.83, 3.88, 5.95, 2.95, "核心体会与未来工作", [
    "体系结构第一性原理：实测 Roofline 与 ptxas/profiler 让每一次代码改动都有定量依据，而非盲目试错。",
    "未来工作 ①：将 tabulate_fusion_se_a 注册为 torch.library.custom_op 接入 .pt2，实现低发射 + 低显存双赢。",
    "未来工作 ②：将已验证 6.30× 加速的 prod_env_mat_a_cpu 原型工程化为第 4 个独立上游 PR。",
    "感谢各位老师评审，请批评指正！",
], TEAL, TEAL_BG, title_size=12.5, body_size=10.5)
set_notes(s12, "最后总结：三个独立优化分支已按上游规范全部就绪并准备推送发起 PR，双仓库结构清晰可一键复现。感谢各位老师聆听，欢迎提问！")

out_path = SLIDES_DIR / "DeePMD_Arch_Opt_Defense.pptx"
prs.save(str(out_path))
print("Saved Defense PPTX to", out_path)
