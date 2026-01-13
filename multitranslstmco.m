% 读取数据
data_2023 = readmatrix('2023年数据.xlsx');
data_2024 = readmatrix('2023年-2024年数据.xlsx');
data_path = 'D:\PM25预测SCI\程序\';

% 提取各变量数据（仅使用CO）
pm25 = [data_2023(:, 6); data_2024(:, 6)];  % PM2.5（目标变量）
co = [data_2023(:, 12); data_2024(:, 12)];    % CO（唯一输入变量）

% 数据分析
num_samples = length(pm25);  % 样本个数
kim = 7;                     % 延时步长
zim = 1;                     % 跨zim个时间点进行预测

% 划分数据集（仅使用CO）
res = [];
for i = 1:num_samples - kim - zim + 1
    if (i + kim - 1 + zim) <= num_samples
        res(i, :) = [co(i:i + kim - 1)', pm25(i + kim + zim - 1)];
    end
end

% 数据集分析
outdim = 1;                                  
num_train_s = length(data_2023);             % 训练集样本个数
f_ = size(res, 2) - outdim;                 % 输入特征长度（1变量×7时间步=7）

% 划分训练集和测试集
P_train = res(1:num_train_s, 1:f_)';
T_train = res(1:num_train_s, f_ + 1:end)';
M = size(P_train, 2);

P_test = res(num_train_s + 1:end, 1:f_)';
T_test = res(num_train_s + 1:end, f_ + 1:end)';
N = size(P_test, 2);

% 数据归一化
[p_train, ps_input] = mapminmax(P_train, 0, 1);
p_test = mapminmax('apply', P_test, ps_input);

[t_train, ps_output] = mapminmax(T_train, 0, 1);
t_test = mapminmax('apply', T_test, ps_output);

p_train = double(reshape(p_train, f_, 1, 1, M));
p_test = double(reshape(p_test, f_, 1, 1, N));
t_train = double(t_train)';
t_test = double(t_test)';

% 将数据转换为单元数组格式
Lp_train = cell(M, 1);
Lp_test = cell(N, 1);
for i = 1:M
    Lp_train{i, 1} = p_train(:, :, 1, i);
end
for i = 1:N
    Lp_test{i, 1} = p_test(:, :, 1, i);
end

% Transformer-LSTM建模（适应新的输入维度）
numChannels = f_;  % 现在为7（1变量×7时间步）
maxPosition = 512;
numHeads = 4;
numKeyChannels = numHeads * 32;

layers = [
    sequenceInputLayer(numChannels, "Name", "input")
    positionEmbeddingLayer(numChannels, maxPosition, "Name", "pos-emb")
    additionLayer(2, "Name", "add")
    selfAttentionLayer(numHeads, numKeyChannels, 'AttentionMask', 'causal', "Name", "self-attn-1")
    selfAttentionLayer(numHeads, numKeyChannels, "Name", "self-attn-2")
    lstmLayer(20, "Name", "lstm")
    reluLayer("Name", "relu_")
    dropoutLayer(0.01, 'Name', 'dropout')
    indexing1dLayer("last", "Name", "indexing")
    fullyConnectedLayer(outdim, "Name", "fc")
    regressionLayer("Name", "regression")
];

lgraph = layerGraph(layers);
lgraph = connectLayers(lgraph, "input", "add/in2");

% 优化后的训练选项
options = trainingOptions('adam', ...
    'MaxEpochs', 500, ...
    'MiniBatchSize', 128, ...
    'Shuffle', 'every-epoch', ...
    'InitialLearnRate', 0.001, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 100, ...
    'L2Regularization', 0.0005, ...
    'GradientThreshold', 1, ...
    'ExecutionEnvironment', 'auto', ...
    'Verbose', 1, ...
    'Plots', 'training-progress', ...
    'ValidationData', {Lp_test, t_test}, ...
    'ValidationFrequency', 30, ...
    'ValidationPatience', 10);

% 网络训练
[net4, Loss4] = trainNetwork(Lp_train, t_train, lgraph, options);

% 预测
t_sim9 = predict(net4, Lp_train);
t_sim10 = predict(net4, Lp_test);

% 数据反归一化
T_sim9 = mapminmax('reverse', t_sim9', ps_output);
T_sim10 = mapminmax('reverse', t_sim10', ps_output);

% 数据格式转换
T_sim9 = double(T_sim9);
T_sim10 = double(T_sim10);
Pred = [T_sim10', data_2024(8:end, 6)];

% 保存预测结果（更新文件名以反映变量变化）
writematrix(Pred, [data_path 'pred-transLSTM变量为风速23-24.xlsx']);

%% 计算并输出预测精度指标
% 提取真实值和预测值
y_true = data_2024(8:end, 6);  % 真实值
y_pred = T_sim10';             % 预测值

% 1. 计算MAE（平均绝对误差）
MAE = mean(abs(y_true - y_pred));

% 2. 计算RMSE（均方根误差）
RMSE = sqrt(mean((y_true - y_pred).^2));

% 3. 计算R²（决定系数）
SS_res = sum((y_true - y_pred).^2);       % 残差平方和
SS_tot = sum((y_true - mean(y_true)).^2); % 总平方和
R2 = 1 - (SS_res / SS_tot);

% 4. 在命令行输出结果
disp('===== 模型评估结果 =====');
fprintf('MAE:%.4f\n', MAE);
fprintf('RMSE:%.4f\n', RMSE);
fprintf('R²:%.4f\n', R2);
disp('========================');