% 设置随机种子，确保结果可重复
rng(42);  % 可以选择任意正整数作为种子
% 读取数据
data_2023 = readmatrix('2023年数据.xlsx');
data_2024 = readmatrix('每月数据.xlsx','Sheet','12');

% 提取第五列（PM2.5 值）
pm25 = [data_2023(:, 5); data_2024(:, 5)];

% 数据分析
num_samples = size(pm25, 1);  % 样本个数
kim = 7;                      % 延时步长
zim = 1;                      % 跨zim个时间点预测

% 划分数据集，包含 PM2.5 数据
res = [];
for i = 1:num_samples - kim - zim + 1
    if (i + kim - 1 + zim) <= num_samples
        res(i, :) = [pm25(i:i + kim - 1)', pm25(i + kim + zim - 1)];
    end
end


% 数据集分析
outdim = 1;                                  
num_train_s = length(data_2023);                           % 训练集样本个数
f_ = size(res, 2) - outdim;                  % 输入特征长度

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

Lp_train = cell(M, 1);
Lp_test = cell(N, 1);
for i = 1:M
    Lp_train{i, 1} = p_train(:, :, 1, i);
end
for i = 1:N
    Lp_test{i, 1} = p_test(:, :, 1, i);
end

% Transformer-LSTM建模
numChannels = f_;
maxPosition = 200;
numHeads = 2;
numKeyChannels = numHeads * 16;

layers = [
    sequenceInputLayer(numChannels, "Name", "input")
    positionEmbeddingLayer(numChannels, maxPosition, "Name", "pos-emb")
    additionLayer(2, "Name", "add")
    selfAttentionLayer(numHeads, numKeyChannels, 'AttentionMask', 'causal', "Name", "self-attn-1")
    selfAttentionLayer(numHeads, numKeyChannels, "Name", "self-attn-2")
    lstmLayer(20, "Name", "lstm")
    reluLayer("Name", "relu_")
    dropoutLayer(0.3, 'Name', 'dropout')
    indexing1dLayer("last", "Name", "indexing")
    fullyConnectedLayer(outdim, "Name", "fc")
    regressionLayer("Name", "regression")
];

lgraph = layerGraph(layers);
lgraph = connectLayers(lgraph, "input", "add/in2");

% 参数设置
options = trainingOptions('adam', ...
    'MaxEpochs', 100, ...
    'MiniBatchSize', 16, ...
    'Shuffle', 'every-epoch', ...
    'InitialLearnRate', 0.01, ...
    'LearnRateDropFactor', 0.2, ...
    'LearnRateDropPeriod', 30, ...
    'L2Regularization', 0.001, ...
    'GradientThreshold', 1, ...
    'ExecutionEnvironment', "auto", ...
    'Verbose', 0, ...
    'Plots', 'none');

% 网络训练
[net4, Loss4] = trainNetwork(Lp_train, t_train, lgraph, options);

% % 损失函数曲线（需要确认 `Loss4` 中是否有 TrainingRMSE 和 TrainingLoss 字段）
% if isfield(Loss4, 'TrainingRMSE')
%     figure;
%     subplot(2, 1, 1);
%     plot(1:length(Loss4.TrainingRMSE), Loss4.TrainingRMSE, 'r-', 'LineWidth', 1);
%     xlabel('迭代次数');
%     ylabel('均方根误差');
%     legend('训练集均方根误差');
%     title('Transformer-LSTM 训练集均方根误差曲线');
%     xlim([1, length(Loss4.TrainingRMSE)]);
%     grid on;
% end
% 
% if isfield(Loss4, 'TrainingLoss')
%     subplot(2, 1, 2);
%     plot(1:length(Loss4.TrainingLoss), Loss4.TrainingLoss, 'b-', 'LineWidth', 1);
%     xlabel('迭代次数');
%     ylabel('损失函数');
%     legend('训练集损失值');
%     title('Transformer-LSTM 训练集损失函数曲线');
%     xlim([1, length(Loss4.TrainingLoss)]);
%     grid on;
% end

% 预测
t_sim9 = predict(net4, Lp_train);
t_sim10 = predict(net4, Lp_test);

% 数据反归一化
T_sim9 = mapminmax('reverse', t_sim9', ps_output);
T_sim10 = mapminmax('reverse', t_sim10', ps_output);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 数据格式转换
y_train_pred = double(T_sim9);
y_test_pred = double(T_sim10);


Pred = [y_test_pred',data_2024(8:end, 5)];
% 计算训练集和测试集的 R², RMSE%, MAE%

% 训练集
y_true_train = T_train'; % 实际值 [M, 1]
y_pred_train = y_train_pred'; % 预测值 [M, 1]

% R²
mean_y_train = mean(y_true_train);
ss_tot_train = sum((y_true_train - mean_y_train).^2);
ss_res_train = sum((y_true_train - y_pred_train).^2);
R2_train = 1 - ss_res_train / ss_tot_train;

% RMSE 和 RMSE%
rmse_train = sqrt(mean((y_true_train - y_pred_train).^2));
rmse_percent_train = (rmse_train / mean_y_train) * 100;

% MAE 和 MAE%
mae_train = mean(abs(y_true_train - y_pred_train));
mae_percent_train = (mae_train / mean_y_train) * 100;

% 测试集
y_true_test = data_2024(8:end, 5); % 实际值 [N, 1]
y_pred_test = y_test_pred'; % 预测值 [N, 1]

% R²
mean_y_test = mean(y_true_test);
ss_tot_test = sum((y_true_test - mean_y_test).^2);
ss_res_test = sum((y_true_test - y_pred_test).^2);
R2_test = 1 - ss_res_test / ss_tot_test;

% RMSE 和 RMSE%
rmse_test = sqrt(mean((y_true_test - y_pred_test).^2));
rmse_percent_test = (rmse_test / mean_y_test) * 100;

% MAE 和 MAE%
mae_test = mean(abs(y_true_test - y_pred_test));
mae_percent_test = (mae_test / mean_y_test) * 100;

% 显示结果
fprintf('训练集 R²: %.4f\n', R2_train);
fprintf('训练集 RMSE%%: %.2f%%\n', rmse_percent_train);
fprintf('训练集 MAE%%: %.2f%%\n', mae_percent_train);
fprintf('测试集 R²: %.4f\n', R2_test);
fprintf('测试集 RMSE%%: %.2f%%\n', rmse_percent_test);
fprintf('测试集 MAE%%: %.2f%%\n', mae_percent_test);


% 保存预测结果

writematrix(Pred, 'pred-trans-lstm23.12终.xlsx');


% 11. 保存测试集评估指标
metrics_test = table(R2_test,rmse_percent_test,mae_percent_test, ...
    'VariableNames', {'R2  ', 'RMSE %', 'MAE %'});

% 14. 保存训练集评估指标
metrics_train = table(R2_train, rmse_percent_train, mae_percent_train, ...
    'VariableNames', {'R2  ', 'RMSE %', 'MAE %'});
% 写入同一个 Excel 文件的不同工作表
writetable(metrics_train, 'metrics-translstm23.12终.xlsx', 'Sheet', 'Train Metrics');
writetable(metrics_test, 'metrics-translstm23.12终.xlsx', 'Sheet', 'Test Metrics');