using BlockSQP2
using BlockSQP2.NLPlayouts

MSTM = BlockDescriptor{nlpMultiStageMatchings}(tag = :MSTM)
MST = BlockDescriptor{nlpMultiStage}(tag = :MST, matchings = MSTM)

MTC1 = BlockDescriptor{nlpMatchings}(tag = :MTC1, parent = MSTM)
MS1 = BlockDescriptor{nlpShootingStages}(tag = :MS1, parent = MST, matchings = MTC1)

H1 = BlockDescriptor{nlpHess}(tag = :H1, parent = MS1)
F1 = BlockDescriptor{nlpFree}(tag = :F1, parent = H1)
lt1 = [(H1, [(F1, 1)])]

M1 = BlockDescriptor{nlpMatching}(tag = :M1, parent = MTC1, input = [F1])
H2 = BlockDescriptor{nlpHess}(tag = :H2, parent = MS1)
D2 = BlockDescriptor{nlpDependent}(tag = :D2, parent = H2, matching = M1)
F2 = BlockDescriptor{nlpFree}(tag = :F2, parent = H2)
lt2 = [(H2, [(D2, 2), (F2, 1)])]

M2 = BlockDescriptor{nlpMatching}(tag = :M2, parent = MTC1, input = [D2, F2])
H3 = BlockDescriptor{nlpHess}(tag = :H3, parent = MS1)
D3 = BlockDescriptor{nlpDependent}(tag = :D3, parent = H3, matching = M2)
F3 = BlockDescriptor{nlpFree}(tag = :F3, parent = H3)
lt3 = [(H3, [(D3, 2), (F3, 1)])]

M3 = BlockDescriptor{nlpMatching}(tag = :M3, parent = MTC1, input = [D3, F3])
H4 = BlockDescriptor{nlpHess}(tag = :H4, parent = MS1)
D4 = BlockDescriptor{nlpDependent}(tag = :D4, parent = H4, matching = M3)
F4 = BlockDescriptor{nlpFree}(tag = :F4, parent = H4)

lt4 = [(H4, [(D4, 2), (F4, 1)])]

MSL1 = [(MS1, reduce(append!, (lt1, lt2, lt3, lt4); init = Tuple{BlockDescriptor, AbstractVector}[]))]
MTCL1 = [(MTC1, [(M1, 2), (M2, 2), (M3, 2)])]


SM = BlockDescriptor{nlpMultiStageMatching}(tag = :SM, parent = MSTM)
Mplaceholder = BlockDescriptor{nlpMatching}(input = [D4, F4])

MTC2 = BlockDescriptor{nlpMatchings}(tag = :MTC2, parent = MSTM)
MS2 = BlockDescriptor{nlpShootingStages}(tag = :MS2, parent = MST, matchings = MTC2)

H12 = BlockDescriptor{nlpHess}(tag = :H12, parent = MS2)
D12 = BlockDescriptor{nlpDependent}(tag = :D12, parent = H12, matching = Mplaceholder)
F12 = BlockDescriptor{nlpFree}(tag = :F12, parent = H12)
lt12 = [(H12, [(D12, 2), (F12, 1)])]

M12 = BlockDescriptor{nlpMatching}(tag = :M12, parent = MTC2, input = [F12])
H22 = BlockDescriptor{nlpHess}(tag = :H22, parent = MS2)
D22 = BlockDescriptor{nlpDependent}(tag = :D22, parent = H22, matching = M12)
F22 = BlockDescriptor{nlpFree}(tag = :F22, parent = H22)
lt22 = [(H22, [(D22, 2), (F22, 1)])]

M22 = BlockDescriptor{nlpMatching}(tag = :M22, parent = MTC2, input = [D22, F22])
H32 = BlockDescriptor{nlpHess}(tag = :H32, parent = MS2)
D32 = BlockDescriptor{nlpDependent}(tag = :D32, parent = H32, matching = M22)
F32 = BlockDescriptor{nlpFree}(tag = :F32, parent = H32)
lt32 = [(H32, [(D32, 2), (F32, 1)])]

M32 = BlockDescriptor{nlpMatching}(tag = :M32, parent = MTC2, input = [D32, F32])
H42 = BlockDescriptor{nlpHess}(tag = :H42, parent = MS2)
D42 = BlockDescriptor{nlpDependent}(tag = :D42, parent = H42, matching = M32)
lt42 = [(H42, [(D42, 2)])]


MSL2 = [(MS2, reduce(append!, (lt12, lt22, lt32, lt42); init = Tuple{BlockDescriptor, AbstractVector}[]))]
MTCL2 = [(MTC2, [(M12, 2), (M22, 2), (M32, 2)])]

vLayoutVec = to_UR([(MST, reduce(append!, (MSL1, MSL2); init = Tuple{BlockDescriptor, AbstractVector}[]))])
cLayoutVec = to_UR([(MSTM, reduce(append!, (MTCL1, [(SM, 2)], MTCL2); init = Tuple{BlockDescriptor, Union{Integer, AbstractVector}}[]))])

vLayout = Layout(vLayoutVec)
cLayout = Layout(cLayoutVec)
nlpLayout = NLPlayout(vLayout, cLayout)