/- 根模块：按功能/组件分组导入全部形式化证明。
   子目录对应 math.md 的阶段与组件：InfoTheory（信息论根基）、
   AntiCollapse（反塌缩机制，下分 SecondOrder / Spectral / Kernel / ReadoutCollapse / Temporal）、
   Encoder（阶段一·编码）、Reasoning（阶段二·对齐与推理/算子谱系）、
   Decoder（阶段三·解码/生成）。scratch/ 下的实验文件不导入。 -/

-- 信息论与率失真根基
import LeanMath.InfoTheory.Entropy
import LeanMath.InfoTheory.InfoTheory
import LeanMath.InfoTheory.Numeric
import LeanMath.InfoTheory.Lossy
import LeanMath.InfoTheory.DataProcessing
import LeanMath.InfoTheory.ConditionalDPI

-- 反塌缩：二阶族
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse
import LeanMath.AntiCollapse.SecondOrder.JEPAAntiCollapse
import LeanMath.AntiCollapse.SecondOrder.AntiCollapseRedundancy
import LeanMath.AntiCollapse.SecondOrder.InitCollapse
import LeanMath.AntiCollapse.SecondOrder.EBReg
import LeanMath.AntiCollapse.SecondOrder.IConE
import LeanMath.AntiCollapse.SecondOrder.CovarianceReg
import LeanMath.AntiCollapse.SecondOrder.Uniformity
import LeanMath.AntiCollapse.SecondOrder.LowVarianceEquilibrium
import LeanMath.AntiCollapse.SecondOrder.EscapeLoss
import LeanMath.AntiCollapse.SecondOrder.EmaVarianceEstimator
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory
import LeanMath.AntiCollapse.SecondOrder.SharedMemoryMasking
import LeanMath.AntiCollapse.SecondOrder.BatchRobustRefactor
import LeanMath.AntiCollapse.SecondOrder.AllOrdersMoment
import LeanMath.AntiCollapse.SecondOrder.DualTimeScale
import LeanMath.AntiCollapse.SecondOrder.AsymmetricEscapeWeighting
import LeanMath.AntiCollapse.SecondOrder.DirectionGuidance
import LeanMath.AntiCollapse.SecondOrder.FiniteSampleGeometry
import LeanMath.AntiCollapse.SecondOrder.CalibrationRefresh
import LeanMath.AntiCollapse.SecondOrder.MbarSpaceUnification
import LeanMath.AntiCollapse.SecondOrder.SingleSampleAnchors
import LeanMath.AntiCollapse.SecondOrder.TraceEnergy
import LeanMath.AntiCollapse.SecondOrder.TraceNormalizedSpectral
import LeanMath.AntiCollapse.SecondOrder.CorrelationSpectral
import LeanMath.AntiCollapse.SecondOrder.GroupedDispersion
import LeanMath.AntiCollapse.SecondOrder.PositionPooledSpectral
import LeanMath.AntiCollapse.SecondOrder.RankDeficiencyMemory
import LeanMath.AntiCollapse.SecondOrder.ChanCurrentGradient
import LeanMath.AntiCollapse.SecondOrder.JointWindowSurrogate
import LeanMath.AntiCollapse.SecondOrder.RFFMeanMemory
import LeanMath.AntiCollapse.SecondOrder.DirectionPrototypeMemory
import LeanMath.AntiCollapse.SecondOrder.JointCrossMoments
import LeanMath.AntiCollapse.SecondOrder.PeiraRidgeSnr
import LeanMath.AntiCollapse.SecondOrder.PooledSequenceSpectral
import LeanMath.AntiCollapse.SecondOrder.SequenceMeanMemoryContract
import LeanMath.AntiCollapse.SecondOrder.SequenceMeanFifo
import LeanMath.AntiCollapse.SecondOrder.UncenteredSpectral
import LeanMath.AntiCollapse.SecondOrder.SampleQueueReg
import LeanMath.AntiCollapse.SecondOrder.ConditionalMemory
import LeanMath.AntiCollapse.SecondOrder.TokenVarianceFloor

-- 反塌缩：谱势族推广
import LeanMath.AntiCollapse.Spectral.SpectralAntiCollapse
import LeanMath.AntiCollapse.Spectral.GeneralizedSpectralAntiCollapse
import LeanMath.AntiCollapse.Spectral.SpectralLogBarrier
import LeanMath.AntiCollapse.Spectral.LowerSpectralPotential
import LeanMath.AntiCollapse.Spectral.MinimumParticipationRatio
import LeanMath.AntiCollapse.Spectral.GroupedSpectralShape
import LeanMath.AntiCollapse.Spectral.WeakDirectionFloor

-- 反塌缩：核 / 全分布推广
import LeanMath.AntiCollapse.Kernel.KernelFullDistribution
import LeanMath.AntiCollapse.Kernel.KernelSpectralPotential

-- 反塌缩：读出塌缩与修复（命题 A/B/C/D）
import LeanMath.AntiCollapse.ReadoutCollapse.AttentionPooling
import LeanMath.AntiCollapse.ReadoutCollapse.AcBufferH
import LeanMath.AntiCollapse.ReadoutCollapse.ReadoutRankCollapse
import LeanMath.AntiCollapse.ReadoutCollapse.EscapeLossFeasibility

-- 反塌缩：时间联合律（无标签屏障，H-JEPA 附录 L.6 time-repulsion）
import LeanMath.AntiCollapse.Temporal.TimeRepulsion

-- 阶段一·编码结构
import LeanMath.Encoder.AssociativeMemory
import LeanMath.Encoder.LoopedEncoder
import LeanMath.Encoder.RhoCompress
import LeanMath.Encoder.ModalityAlignment
import LeanMath.Encoder.InferenceCompress
import LeanMath.Encoder.SharedPrivateSplit
import LeanMath.Encoder.BackboneArchitecture
import LeanMath.Encoder.RelationField
import LeanMath.Encoder.EncoderPaddingInvariance
import LeanMath.Encoder.SharedZBoundary
import LeanMath.Encoder.MaskedJepaLoss
import LeanMath.Encoder.ModalDropoutViews
import LeanMath.Encoder.MaskedL1Prediction
import LeanMath.Encoder.MaskedStatPrediction
import LeanMath.Encoder.RegionTargetJepa
import LeanMath.Encoder.PairedHSIC
import LeanMath.Encoder.DenseCrossModalCE
import LeanMath.Encoder.ResidualNormalization
import LeanMath.Encoder.ModalityUpdateScope
import LeanMath.Encoder.CounterfactualSourceRanking
import LeanMath.Encoder.TargetLogitMargin
import LeanMath.Encoder.PairedContrastive
import LeanMath.Encoder.SampleSigLIP
import LeanMath.Encoder.TeacherGramAlign
import LeanMath.Encoder.CrossPoolDistill
import LeanMath.Encoder.TeacherMemoryDistill
import LeanMath.Encoder.IsometricProjection
import LeanMath.Encoder.HeadGeometry
import LeanMath.Encoder.SSMScanScale
import LeanMath.Encoder.JepaTarget
import LeanMath.Encoder.LinearSourceReader
import LeanMath.Encoder.LinearContrastHead
import LeanMath.Encoder.MaskedAttentionPool
import LeanMath.Encoder.ConditionalCrossAttentionPool
import LeanMath.Encoder.TeacherTokenAnchor
import LeanMath.Encoder.TeacherKeyContrast
import LeanMath.Encoder.EmaCosineSchedule
import LeanMath.Encoder.LossWeightScaling
import LeanMath.Encoder.PacSpectralGate
import LeanMath.Encoder.EmbeddingLowRankInit
import LeanMath.Encoder.FrozenTokenAnchor
import LeanMath.Encoder.CenteredFrozenAnchor
import LeanMath.Encoder.CenteredCosineAnchor
import LeanMath.Encoder.WhitenedAnchorProjection
import LeanMath.Encoder.FrozenFrontendAblation
import LeanMath.Encoder.AlternatingFreeze
import LeanMath.Encoder.ZeroAttentionUtility
import LeanMath.Encoder.NativePoolerDistill
import LeanMath.Encoder.NativePoolerResidual
import LeanMath.Encoder.MultiSourceRanking
import LeanMath.Encoder.CrossDecoderGradProjection
import LeanMath.Encoder.TangentSpectralFrechet
import LeanMath.Encoder.LorentzConeTransport
import LeanMath.Encoder.HyperbolicMeanAndConeOptimality
import LeanMath.Encoder.NativeTokenDistill
import LeanMath.Encoder.DecoderValidProtocol
import LeanMath.Encoder.CrossPredictionRouting
import LeanMath.Encoder.LossAttribution
import LeanMath.Encoder.ReaderSpikingAdapter
import LeanMath.Encoder.CenteredAnchorEnergyGate
import LeanMath.Encoder.AnchorSpectralInterpolation
import LeanMath.Encoder.IntermediateCosineAnchor
import LeanMath.Encoder.DirectContextTarget
import LeanMath.Encoder.ContextReconstruction
import LeanMath.Encoder.SSMTokenCentering
import LeanMath.Encoder.CenteredPrediction
import LeanMath.Encoder.TextTowerFrontend
import LeanMath.Encoder.UniversalZCore

-- 阶段二·对齐与推理 / 算子谱系
import LeanMath.Reasoning.CaptionBagObjective
import LeanMath.Reasoning.CaptionBagCalibration
import LeanMath.Reasoning.ValidatorPairing
import LeanMath.Reasoning.Affine
import LeanMath.Reasoning.Contractive
import LeanMath.Reasoning.FixedPoint
import LeanMath.Reasoning.Semigroup
import LeanMath.Reasoning.SharedZAlgebra
import LeanMath.Reasoning.LoopedZReasoner
import LeanMath.Reasoning.DiscreteOperator
import LeanMath.Reasoning.CellBanach
import LeanMath.Reasoning.SpectralSandwich
import LeanMath.Reasoning.TemporalHierarchy
import LeanMath.Reasoning.LiquidTransient
import LeanMath.Reasoning.SelectiveScanSpectral
import LeanMath.Reasoning.Curriculum
import LeanMath.Reasoning.CurriculumGating
import LeanMath.Reasoning.CurriculumDynamicGating
import LeanMath.Reasoning.StreamingFeedback
import LeanMath.Reasoning.ActionFeedbackCore

-- 阶段三·解码 / 生成
import LeanMath.Decoder.ImageReconReduction
import LeanMath.Decoder.ImageConditionalFlow
import LeanMath.Decoder.Retraction
