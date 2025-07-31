hidden 是一个用来加水印的模型，它训练了一个编码器，一个解码器，目标就是编码器来给模型添加水印信息，使得添加完的向量和添加后的向量基本不变；解码器就是保证解得的水印信息和原本的水印信息差别不大

我们研究的目的是判断一个向量数据库的来源，对于无损的添加水印的方法，是经过一个autoencoder，他会输出一个重建好的向量和一个重建向量与原始向量的loss，我们根据loss的空间特征（也就是水印信息）去判断是否属于一个空间。

那么对于验证来说，已经有了一个训练好的autoencoder，这样的话只要计算一个新输入的向量经过autoencoder的损失（水印信息），就可以判断是否是属于一个空间。

也就是说，最本质的验证方式就是去判断水印信息是否一致。

这样的话，对于hidden有损的混淆方式，也是验证是否新输入的向量的水印信息和我们本来的水印信息一致。

但是混淆导致的后果就是，假设新输入的向量是已经encoder好的带水印信息的向量（所以这里要保存添加水印之后的向量），混淆的时候让这个向量随机不同维度随机打乱，再看decoder是否可以正确解码得到水印信息，那这里会有两个问题，第一，encoder需不需要改变？encoder本质是添加水印的，攻击者拿到的就是encoder之后的向量，再进行混淆，所以encoder不需要改变；第二，decoder怎么变？原本decoder训练的方向（也就是loss的设置，loss是原始水印信息和添加之后水印信息的差值）就是使得解码器可以解码正确的水印信息，所以现在只是在decoder加入一层用来模糊位置信息就可以

所以最终需要修改的地方就是decoder

而对于验证模型是否可以正确解码得到水印信息，我需要保存val添加水印后的向量和原本的水印信息，然后对这些向量的维度随机打乱作为我的test，然后对于test进行decoder，最后看得到的loss是多少

训练decoder时，每个batch都对输入向量做不同的随机置换，这样decoder才能学会“无视顺序”。
可以考虑用Deep Sets等结构替换decoder的前几层
验证时，多次随机置换同一个向量，统计平均解码loss和bitwise-error，结果可能更稳健。

与autoencoder的区别：
1、本来就有固定的水印信息，所以可以直接验证
2、只需要修改decoder，因为攻击者拿不到encoder，拿到的是encoder之后的向量
3、autoencoder整体相当于hidden的encoder，所以还需实现打乱顺序之后的decoder验证

随机打乱：
比特错误率0.5
同一个水印向量，每次送入decoder时，维度顺序都不一样
神经网络只能学到“输入和输出之间的稳定映射关系”，但每次都把输入顺序打乱，网络根本无法捕捉到任何规律
只有在训练和测试时用同一个打乱顺序（即permutation固定），模型才有可能学会“如何还原被混淆的向量”

deepSets：
decoder前面加一层 Deep Sets（phi+sum pooling），实现置换不变性
如果攻击者可以随意打乱向量的维度顺序，判别器如果还是普通MLP结构，就会对顺序敏感，容易被混淆攻击绕过。只有判别器也具备置换不变性，才能在“输入顺序被打乱”的情况下，依然正确判断“带水印/未带水印”的向量。

```
self.phi = nn.Sequential(
    nn.Linear(1, features),    # 每个维度单独MLP
    nn.ReLU(),
    nn.Linear(features, features),
    nn.ReLU()
)

x = x.sum(dim=1)  # 对所有维度求和

self.layers = nn.Sequential(*layers)  # 你的LinearBNRelu层

```

输入: [a, b, c, d]
  │
每个元素分别经过phi
  ↓
[phi(a), phi(b), phi(c), phi(d)]
  │
sum pooling（对所有特征求和）
  ↓
z = phi(a) + phi(b) + phi(c) + phi(d)
  │
rho处理（后续MLP）
  ↓
输出

batch_0.pkl: MSE=0.2691, bitwise-error=0.4344
batch_1.pkl: MSE=0.2695, bitwise-error=0.4521
batch_10.pkl: MSE=0.2860, bitwise-error=0.4458
batch_100.pkl: MSE=0.2785, bitwise-error=0.4604
batch_101.pkl: MSE=0.2611, bitwise-error=0.4198
batch_102.pkl: MSE=0.2834, bitwise-error=0.4729
batch_103.pkl: MSE=0.2673, bitwise-error=0.4437
batch_104.pkl: MSE=0.2716, bitwise-error=0.4323
batch_105.pkl: MSE=0.2755, bitwise-error=0.4375
batch_106.pkl: MSE=0.2919, bitwise-error=0.4344
batch_107.pkl: MSE=0.2792, bitwise-error=0.4500
batch_11.pkl: MSE=0.2755, bitwise-error=0.4521
batch_12.pkl: MSE=0.2776, bitwise-error=0.4531
batch_13.pkl: MSE=0.2797, bitwise-error=0.4583
batch_14.pkl: MSE=0.2719, bitwise-error=0.4437
batch_15.pkl: MSE=0.2710, bitwise-error=0.4219
batch_16.pkl: MSE=0.2561, bitwise-error=0.4042
batch_17.pkl: MSE=0.2730, bitwise-error=0.4542
batch_18.pkl: MSE=0.2719, bitwise-error=0.4458
batch_19.pkl: MSE=0.2819, bitwise-error=0.4615
batch_2.pkl: MSE=0.2782, bitwise-error=0.4552
batch_20.pkl: MSE=0.2807, bitwise-error=0.4469
batch_21.pkl: MSE=0.2822, bitwise-error=0.4563
batch_22.pkl: MSE=0.2780, bitwise-error=0.4583
batch_23.pkl: MSE=0.2839, bitwise-error=0.4510
batch_24.pkl: MSE=0.2823, bitwise-error=0.4573
batch_25.pkl: MSE=0.2637, bitwise-error=0.4240
batch_26.pkl: MSE=0.2795, bitwise-error=0.4375
batch_27.pkl: MSE=0.2754, bitwise-error=0.4521
batch_28.pkl: MSE=0.2657, bitwise-error=0.4437
batch_29.pkl: MSE=0.2743, bitwise-error=0.4479
batch_3.pkl: MSE=0.2677, bitwise-error=0.4271
batch_30.pkl: MSE=0.2643, bitwise-error=0.4365
batch_31.pkl: MSE=0.2726, bitwise-error=0.4333
batch_32.pkl: MSE=0.2837, bitwise-error=0.4427
batch_33.pkl: MSE=0.2579, bitwise-error=0.4042
batch_34.pkl: MSE=0.2628, bitwise-error=0.4177
batch_35.pkl: MSE=0.2817, bitwise-error=0.4406
batch_36.pkl: MSE=0.2751, bitwise-error=0.4417
batch_37.pkl: MSE=0.2886, bitwise-error=0.4781
batch_38.pkl: MSE=0.2754, bitwise-error=0.4396
batch_39.pkl: MSE=0.2839, bitwise-error=0.4510
batch_4.pkl: MSE=0.2922, bitwise-error=0.4771
batch_40.pkl: MSE=0.2703, bitwise-error=0.4375
batch_41.pkl: MSE=0.2642, bitwise-error=0.4333
batch_42.pkl: MSE=0.2751, bitwise-error=0.4490
batch_43.pkl: MSE=0.2827, bitwise-error=0.4448
batch_44.pkl: MSE=0.2775, bitwise-error=0.4542
batch_45.pkl: MSE=0.2833, bitwise-error=0.4823
batch_46.pkl: MSE=0.2679, bitwise-error=0.4448
batch_47.pkl: MSE=0.2664, bitwise-error=0.4406
batch_48.pkl: MSE=0.2675, bitwise-error=0.4375
batch_49.pkl: MSE=0.2768, bitwise-error=0.4448
batch_5.pkl: MSE=0.2601, bitwise-error=0.4260
batch_50.pkl: MSE=0.2618, bitwise-error=0.4208
batch_51.pkl: MSE=0.2841, bitwise-error=0.4625
batch_52.pkl: MSE=0.2808, bitwise-error=0.4531
batch_53.pkl: MSE=0.2762, bitwise-error=0.4313
batch_54.pkl: MSE=0.2767, bitwise-error=0.4479
batch_55.pkl: MSE=0.2661, bitwise-error=0.4302
batch_56.pkl: MSE=0.2807, bitwise-error=0.4469
batch_57.pkl: MSE=0.2689, bitwise-error=0.4385
batch_58.pkl: MSE=0.2723, bitwise-error=0.4302
batch_59.pkl: MSE=0.2676, bitwise-error=0.4302
batch_6.pkl: MSE=0.2690, bitwise-error=0.4240
batch_60.pkl: MSE=0.2747, bitwise-error=0.4385
batch_61.pkl: MSE=0.2761, bitwise-error=0.4323
batch_62.pkl: MSE=0.2761, bitwise-error=0.4583
batch_63.pkl: MSE=0.2786, bitwise-error=0.4656
batch_64.pkl: MSE=0.2751, bitwise-error=0.4594
batch_65.pkl: MSE=0.2867, bitwise-error=0.4667
batch_66.pkl: MSE=0.2735, bitwise-error=0.4500
batch_67.pkl: MSE=0.2689, bitwise-error=0.4354
batch_68.pkl: MSE=0.2795, bitwise-error=0.4646
batch_69.pkl: MSE=0.2743, bitwise-error=0.4417
batch_7.pkl: MSE=0.2725, bitwise-error=0.4542
batch_70.pkl: MSE=0.2832, bitwise-error=0.4615
batch_71.pkl: MSE=0.2676, bitwise-error=0.4250
batch_72.pkl: MSE=0.2682, bitwise-error=0.4448
batch_73.pkl: MSE=0.2712, bitwise-error=0.4385
batch_74.pkl: MSE=0.2735, bitwise-error=0.4406
batch_75.pkl: MSE=0.2796, bitwise-error=0.4344
batch_76.pkl: MSE=0.2881, bitwise-error=0.4573
batch_77.pkl: MSE=0.2766, bitwise-error=0.4510
batch_78.pkl: MSE=0.2625, bitwise-error=0.4177
batch_79.pkl: MSE=0.2866, bitwise-error=0.4437
batch_8.pkl: MSE=0.2854, bitwise-error=0.4656
batch_80.pkl: MSE=0.2772, bitwise-error=0.4396
batch_81.pkl: MSE=0.2822, bitwise-error=0.4500
batch_82.pkl: MSE=0.2807, bitwise-error=0.4344
batch_83.pkl: MSE=0.2584, bitwise-error=0.4104
batch_84.pkl: MSE=0.2770, bitwise-error=0.4417
batch_85.pkl: MSE=0.2798, bitwise-error=0.4406
batch_86.pkl: MSE=0.2657, bitwise-error=0.4271
batch_87.pkl: MSE=0.2775, bitwise-error=0.4781
batch_88.pkl: MSE=0.2733, bitwise-error=0.4542
batch_89.pkl: MSE=0.2912, bitwise-error=0.4760
batch_9.pkl: MSE=0.2765, bitwise-error=0.4417
batch_90.pkl: MSE=0.2651, bitwise-error=0.4260
batch_91.pkl: MSE=0.2689, bitwise-error=0.4479
batch_92.pkl: MSE=0.2688, bitwise-error=0.4208
batch_93.pkl: MSE=0.2900, bitwise-error=0.4740
batch_94.pkl: MSE=0.2740, bitwise-error=0.4250
batch_95.pkl: MSE=0.2594, bitwise-error=0.4333
batch_96.pkl: MSE=0.2751, bitwise-error=0.4458
batch_97.pkl: MSE=0.2833, bitwise-error=0.4479
batch_98.pkl: MSE=0.2807, bitwise-error=0.4365
batch_99.pkl: MSE=0.2688, bitwise-error=0.4292

gnn
拓扑的定义
输入维度增大
transformer
前置处理（恢复维度信息）