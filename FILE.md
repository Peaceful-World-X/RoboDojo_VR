# 本次导入范围

以下路径相对于仓库根目录。`[A]` 表示新增文件或目录，目录包含其下的源码和配置。原始提交历史、机器清单、运行日志、采集样本、模型、原生二进制和大型第三方依赖未纳入 Git。

```text
RoboDojo_VR/
├── [A] vr-teleop.sh、vr.sh             启动仿真和手柄输入，管理回合
├── [A] vr/                             主循环、位姿映射、IK、录制和预览
├── [A] host_input/                     宿主输入、协议、模拟输入和原生构建
├── [A] host_source/                    配套的 XRoboToolkit Python 绑定
├── [A] bundle/RoboDojo/                双臂仿真环境、任务、配置和动作接口
├── [A] robodojo_capture/               键盘控制、轨迹回放和数据处理
├── [A] config/、config.json            VR 校准、部署和键盘采集配置
├── [A] docker/、.dockerignore          仿真镜像构建
├── [A] scripts/                        部署、检查、录制验证和依赖恢复
├── [A] tests/                          双臂控制、录制和仿真适配回归测试
├── [A] docs/                           操作、输入协议和分阶段验证
└── [A] README.md、FILE.md、.gitignore  入口说明、源码范围和本地文件排除
```

保留 [RoboDojo 许可](bundle/RoboDojo/LICENSE)、[XRoboToolkit 示例项目许可](host_source/XRoboToolkit-Teleop-Sample-Python/LICENSE) 和 [Python 绑定许可](host_source/XRoboToolkit-Teleop-Sample-Python/dependencies/XRoboToolkit-PC-Service-Pybind-src/LICENSE)。外部依赖、SDK、仿真资产和镜像各自适用其原有许可。
