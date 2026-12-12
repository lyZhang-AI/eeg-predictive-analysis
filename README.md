# EEG 实验分析代码

包含 EEG 预处理、RSA、时频/ITPC、LaBraM–MERT 联合模型、消融与统计分析。

## 目录

- `matlab/`：原采样率因果 FIR、500 Hz 抽取、ICA、分段及时频功率。
- `analysis/`：输入构建、被试五折与模板五折、联合训练、评估、消融和统计。
- `configs/`：62 通道、±70 µV 阈值及完整模型参数。
- `inputs/`：原始数据及标签表的字段格式。
- `vendor/`：LaBraM 骨干源码及其许可证。

## 依赖

MATLAB：Signal Processing Toolbox、EEGLAB、Firfilt、CNT 导入支持、ICLabel；时频分析另需 FieldTrip。

Python：见 `requirements.txt` 和 `requirements-decoding.txt`。IDyOM 目标可从数据表导入，或通过外部 IDyOMpy 源码生成。
