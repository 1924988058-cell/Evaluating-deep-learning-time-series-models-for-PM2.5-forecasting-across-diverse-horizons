% 读取数据
% data_2023 = readmatrix('不2023年数据.xlsx','Sheet','23.11-24.9');
% data_2024 = readmatrix('不2023年数据.xlsx','Sheet','24.10');
data_2023 = readmatrix('2023年数据.xlsx');
data_2024 = readmatrix('2024半年.xlsx','Sheet','1st half year');
% 提取第五列（PM2.5 值）及 NO2 和 CO 数据
pm25 = [data_2023(:, 5); data_2024(:, 5)];
co = [data_2023(:, 1); data_2024(:, 1)];
no2 = [data_2023(:, 2); data_2024(:, 2)];
o3 = [data_2023(:, 3); data_2024(:, 3)];
so2 = [data_2023(:, 4); data_2024(:, 4)];
T = [data_2023(:, 6); data_2024(:, 6)];
P = [data_2023(:, 7); data_2024(:, 7)];
Prec = [data_2023(:, 8); data_2024(:, 8)];
WS = [data_2023(:, 9); data_2024(:, 9)];
% 数据分析
num_samples = size(pm25, 1);  % 样本个数
kim = 7;                      % 延时步长
zim = 1;                      % 跨zim个时间点预测

% 划分数据集，包含 PM2.5、NO2 和 CO 数据
res = [];
for i = 1:num_samples - kim - zim + 1
    if (i + kim - 1 + zim) <= num_samples
        res(i, :) = [pm25(i:i + kim - 1)', co(i:i + kim - 1)', pm25(i + kim + zim - 1)];
    end
end

% 数据集分析
outdim = 1;                      % 最后一列为输出
num_train_s = length(data_2023);               % 指定训练集样本个数
f_ = size(res, 2) - outdim;      % 输入特征长度

% 划分训练集和测试集
P_train = res(1:num_train_s, 1:f_)';
T_train = res(1:num_train_s, f_ + 1:end)';
M = size(P_train, 2);

P_test = res(num_train_s + 1:end, 1:f_)';
T_test = res(num_train_s + 1:end, f_ + 1:end)';
N = size(P_test, 2);

% 数据归一化（基于训练集和测试集的综合最大最小值）
% 合并训练集和测试集
P_all = [P_train, P_test]; % 合并输入特征
T_all = [T_train, T_test]; % 合并目标变量

% 归一化输入特征
[p_all, ps_input] = mapminmax(P_all, 0, 1);
p_train = p_all(:, 1:size(P_train, 2)); % 提取训练集部分
p_test = p_all(:, size(P_train, 2)+1:end); % 提取测试集部分

% 归一化目标变量
[t_all, ps_output] = mapminmax(T_all, 0, 1);
t_train = t_all(:, 1:size(T_train, 2)); % 提取训练集部分
t_test = t_all(:, size(T_train, 2)+1:end); % 提取测试集部分

% 转换为模型所需的格式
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

% Transformer 建模
numChannels = f_;
maxPosition = 512;
numHeads = 4;
numKeyChannels = numHeads * 32;

layers = [
    sequenceInputLayer(numChannels, "Name", "input")
    positionEmbeddingLayer(numChannels, maxPosition, "Name", "pos-emb")
    additionLayer(2, "Name", "add")
    selfAttentionLayer(numHeads, numKeyChannels, 'AttentionMask', 'causal', "Name", "self-attn-1")
    selfAttentionLayer(numHeads, numKeyChannels, "Name", "self-attn-2")
    indexing1dLayer("last", "Name", "indexing")
    fullyConnectedLayer(outdim, "Name", "fc")
    regressionLayer("Name", "regression")
];

lgraph = layerGraph(layers);
lgraph = connectLayers(lgraph, "input", "add/in2");

% 参数设置
options = trainingOptions('adam', ...
    'MaxEpochs', 200, ...
    'MiniBatchSize', 256, ...
    'Shuffle', 'every-epoch', ...
    'InitialLearnRate', 0.001, ...
    'LearnRateDropFactor', 0.1, ...
    'LearnRateDropPeriod', 250, ...
    'L2Regularization', 0.005, ...
    'GradientThreshold', 10, ...
    'ExecutionEnvironment', "auto", ...
    'Verbose', 0, ...
    'Plots', 'none');
% options = trainingOptions('adam', ...
%     'MaxEpochs', 400, ...
%     'MiniBatchSize', 256, ...
%     'Shuffle', 'every-epoch', ...
%     'InitialLearnRate', 0.001, ...
%     'LearnRateDropFactor', 0.1, ...
%     'LearnRateDropPeriod', 350, ...
%     'L2Regularization', 0.0001, ...
%     'GradientThreshold', 10, ...
%     'ExecutionEnvironment', "auto", ...
%     'Verbose', 0, ...
%     'Plots', 'none');
% 网络训练
[net3, Loss3] = trainNetwork(Lp_train, t_train, lgraph, options);

% % 损失函数曲线
% figure;
% subplot(2, 1, 1);
% plot(1:length(Loss3.TrainingRMSE), Loss3.TrainingRMSE, 'r-', 'LineWidth', 1);
% xlabel('迭代次数');
% ylabel('均方根误差');
% legend('训练集均方根误差');
% title('Transformer 训练集均方根误差曲线');
% xlim([1, length(Loss3.TrainingRMSE)]);
% grid on;
% 
% subplot(2, 1, 2);
% plot(1:length(Loss3.TrainingLoss), Loss3.TrainingLoss, 'b-', 'LineWidth', 1);
% xlabel('迭代次数');
% ylabel('损失函数');
% legend('训练集损失值');
% title('Transformer 训练集损失函数曲线');
% xlim([1, length(Loss3.TrainingLoss)]);
% grid on;

% 预测
t_sim7 = predict(net3, Lp_train);
t_sim8 = predict(net3, Lp_test);

% 数据反归一化
T_sim7 = mapminmax('reverse', t_sim7', ps_output);
T_sim8 = mapminmax('reverse', t_sim8', ps_output);

% 检查输出尺寸
T_sim7 = double(T_sim7);
T_sim8 = double(T_sim8);

Pred = [data_2024(8:end, 5),T_sim8'];%%%%%%%%%测试集的预测数据和真实数据
train_Pred = [data_2023(:,5),T_sim7'];%%%%%%%%%训练集的真实数据和预测数据

% % 保存预测结果
% writematrix(Pred, 'pred-multi-trans-4pollu.xlsx');
% 

% % 9. 计算评估指标

metrics = calculate_metrics(Pred);

% Display results
fprintf('testR²: %.4f\n', metrics.R2);
fprintf('testRMSE%%: %.2f%%\n', metrics.RMSE_percent);
fprintf('testMAE%%: %.2f%%\n', metrics.MAE_percent);


metrics2 = calculate_metrics(train_Pred);

% Display results
fprintf('trainR²: %.4f\n', metrics2.R2);
fprintf('trainRMSE%%: %.2f%%\n', metrics2.RMSE_percent);
fprintf('trainMAE%%: %.2f%%\n', metrics2.MAE_percent);

% ================================
% 保存测试集真实值和预测值
% ================================
test_result = [{'真实值', '预测值'}; num2cell(Pred)];
writecell(test_result, 'pred-multi-trans-CO.xlsx', 'Sheet', '测试集结果');

% ================================
% 训练集精度（横向放置：R²、RMSE、MAE）
% ================================
train_metrics_table = {
    '指标',       'R²',              'RMSE (%)',            'MAE (%)';
    '值',         metrics2.R2,       metrics2.RMSE_percent, metrics2.MAE_percent
};
writecell(train_metrics_table, 'pred-multi-trans-CO季度3表格里面再调试.xlsx', 'Sheet', '训练集精度');

% ================================
% 测试集精度（横向放置：R²、RMSE、MAE）
% ================================
test_metrics_table = {
    '指标',       'R²',           'RMSE (%)',        'MAE (%)';
    '值',         metrics.R2,     metrics.RMSE_percent, metrics.MAE_percent
};
writecell(test_metrics_table, 'pred-multi-trans-CO季度3表格里面再调试.xlsx', 'Sheet', '测试集精度');

