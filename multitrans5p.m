% 1. 加载数据
data2023 = readmatrix('2023年数据.xlsx');
pm25_data_2023 = data2023(:,5);  % 2023 年 PM2.5 数据（训练集）
co_data_2023 = data2023(:,1);    % 2023 年 CO 数据
no2_data_2023 = data2023(:,2);   % 2023 年 NO2 数据
o3_data_2023 = data2023(:,3);    % 2023 年 O3 数据
so2_data_2023 = data2023(:,4);   % 2023 年 SO2 数据
T_data_2023 = data2023(:,6);     % 2023 年 温度数据
P_data_2023 = data2023(:,7);     % 2023 年 气压数据
Prec_data_2023 = data2023(:,8);  % 2023 年 降水量数据
WS_data_2023 = data2023(:,9);    % 2023 年 风速数据

data2024 = readmatrix('2024半年.xlsx','Sheet','1st half year');
pm25_data_2024 = data2024(:,5);  % 2024 年 PM2.5 数据（测试集）
co_data_2024 = data2024(:,1);    % 2024 年 CO 数据
no2_data_2024 = data2024(:,2);   % 2024 年 NO2 数据
o3_data_2024 = data2024(:,3);    % 2024 年 O3 数据
so2_data_2024 = data2024(:,4);   % 2024 年 SO2 数据
T_data_2024 = data2024(:,6);     % 2024 年 温度数据
P_data_2024 = data2024(:,7);     % 2024 年 气压数据
Prec_data_2024 = data2024(:,8);  % 2024 年 降水量数据
WS_data_2024 = data2024(:,9);    % 2024 年 风速数据

% 2. 归一化处理
% 定义归一化函数
normalizeData = @(x, min_x, max_x) (x - min_x) / (max_x - min_x);
denormalizeData = @(x_norm, min_x, max_x) x_norm * (max_x - min_x) + min_x;

pm25_data = [pm25_data_2023; pm25_data_2024];
co_data = [co_data_2023; co_data_2024];
no2_data = [no2_data_2023; no2_data_2024];
o3_data = [o3_data_2023; o3_data_2024];
so2_data = [so2_data_2023; so2_data_2024];
T_data = [T_data_2023; T_data_2024];
P_data = [P_data_2023; P_data_2024];
Prec_data = [Prec_data_2023; Prec_data_2024];
WS_data = [WS_data_2023; WS_data_2024];

pm25_data_2023_norm = normalizeData(pm25_data_2023, min(pm25_data), max(pm25_data));
pm25_data_2024_norm = normalizeData(pm25_data_2024, min(pm25_data), max(pm25_data));
co_data_2023_norm = normalizeData(co_data_2023, min(co_data), max(co_data));
no2_data_2023_norm = normalizeData(no2_data_2023, min(no2_data), max(no2_data));
o3_data_2023_norm = normalizeData(o3_data_2023, min(o3_data), max(o3_data));
so2_data_2023_norm = normalizeData(so2_data_2023, min(so2_data), max(so2_data));
T_data_2023_norm = normalizeData(T_data_2023, min(T_data), max(T_data)); 
P_data_2023_norm = normalizeData(P_data_2023, min(P_data), max(P_data)); 
Prec_data_2023_norm = normalizeData(Prec_data_2023, min(Prec_data), max(Prec_data)); 
WS_data_2023_norm = normalizeData(WS_data_2023, min(WS_data), max(WS_data)); 

co_data_2024_norm = normalizeData(co_data_2024, min(co_data), max(co_data)); 
no2_data_2024_norm = normalizeData(no2_data_2024, min(no2_data), max(no2_data)); 
o3_data_2024_norm = normalizeData(o3_data_2024, min(o3_data), max(o3_data)); 
so2_data_2024_norm = normalizeData(so2_data_2024, min(so2_data), max(so2_data)); 
T_data_2024_norm = normalizeData(T_data_2024, min(T_data), max(T_data));
P_data_2024_norm = normalizeData(P_data_2024, min(P_data), max(P_data)); 
Prec_data_2024_norm = normalizeData(Prec_data_2024, min(Prec_data), max(Prec_data)); 
WS_data_2024_norm = normalizeData(WS_data_2024, min(WS_data), max(WS_data)); 

% 3. 提取标准化的训练和测试数据（从第一行开始）
X_train_factors_norm = [co_data_2023_norm, no2_data_2023_norm, o3_data_2023_norm, so2_data_2023_norm];  % 辅助变量归一化
Y_train_pm_norm = pm25_data_2023_norm;          % PM2.5 归一化
X_test_factors_norm = [co_data_2024_norm, no2_data_2024_norm, o3_data_2024_norm, so2_data_2024_norm];    % 测试集辅助变量归一化
Y_test_pm_norm = pm25_data_2024_norm;

% 4. 设置滑动窗口大小
look_back = 7;  % 使用过去7天的数据来预测下一天

% 初始化训练数据
num_train_samples = length(Y_train_pm_norm) - look_back;
X_train = cell(num_train_samples, 1);  % 使用 cell 数组存储每个样本的序列
Y_train = zeros(num_train_samples, 1); % 目标值

% 填充训练数据
for i = 1:num_train_samples
    % 每个样本的输入为 [7天 × 5特征]，转置为 [5特征 × 7天]
    X_sample = [Y_train_pm_norm(i:i + look_back - 1)'; ...
                X_train_factors_norm(i:i + look_back - 1, :)'];
    X_train{i} = X_sample;  % 存储到 cell 数组中
    Y_train(i) = Y_train_pm_norm(i + look_back);  % 存储目标值
end

% 准备测试数据
num_test_samples = length(Y_test_pm_norm) - look_back;
X_test = cell(num_test_samples, 1);  % 使用 cell 数组存储测试数据
Y_test = zeros(num_test_samples, 1); % 目标值

for i = 1:num_test_samples
    % 每个测试样本为 [5 × 7] 的矩阵
    X_sample = [Y_test_pm_norm(i:i + look_back - 1)'; ...
                X_test_factors_norm(i:i + look_back - 1, :)'];
    X_test{i} = X_sample;
    Y_test(i) = Y_test_pm_norm(i + look_back);
end

% 5. 定义 Transformer 网络结构
numChannels = 5;  % 输入的特征数（PM2.5 + 4个辅助变量）
maxPosition = 200;  % 最大位置编码长度
numHeads = 5;  % 注意力头数
numKeyChannels = numHeads * 16;  % 每个头的键维度
ffnHiddenSize = 200;  % 前馈网络隐藏层大小

layers = [
    sequenceInputLayer(numChannels, "Name", "input")
    positionEmbeddingLayer(numChannels, maxPosition, "Name", "pos-emb")
    additionLayer(2, "Name", "add-pos")
    
    % 第一个 Transformer 块
    layerNormalizationLayer("Name", "norm-1")
    selfAttentionLayer(numHeads, numKeyChannels, 'AttentionMask', 'causal', "Name", "self-attn-1")
    additionLayer(2, "Name", "add-attn-1")
    layerNormalizationLayer("Name", "norm-ffn-1")
    fullyConnectedLayer(ffnHiddenSize, "Name", "ffn-1-1")
    reluLayer("Name", "relu-1")
    fullyConnectedLayer(numChannels, "Name", "ffn-1-2")
    additionLayer(2, "Name", "add-ffn-1")
    
    % 第二个 Transformer 块
    layerNormalizationLayer("Name", "norm-2")
    selfAttentionLayer(numHeads, numKeyChannels, 'AttentionMask', 'causal', "Name", "self-attn-2")
    additionLayer(2, "Name", "add-attn-2")
    layerNormalizationLayer("Name", "norm-ffn-2")
    fullyConnectedLayer(ffnHiddenSize, "Name", "ffn-2-1")
    reluLayer("Name", "relu-2")
    fullyConnectedLayer(numChannels, "Name", "ffn-2-2")
    additionLayer(2, "Name", "add-ffn-2")
    
    % 输出处理
    layerNormalizationLayer("Name", "norm-final")
    globalAveragePooling1dLayer("Name", "global-avg-pool")
    dropoutLayer(0.3, "Name", "dropout")
    fullyConnectedLayer(1, "Name", "fc")
    regressionLayer("Name", "regression")
];

lgraph = layerGraph(layers);
% 连接残差连接
lgraph = connectLayers(lgraph, "input", "add-pos/in2");
lgraph = connectLayers(lgraph, "add-pos", "add-attn-1/in2");
lgraph = connectLayers(lgraph, "norm-ffn-1", "add-ffn-1/in2");
lgraph = connectLayers(lgraph, "add-ffn-1", "add-attn-2/in2");
lgraph = connectLayers(lgraph, "norm-ffn-2", "add-ffn-2/in2");

% 6. 设置训练参数
options = trainingOptions('adam', ...
    'MaxEpochs', 200, ...
    'MiniBatchSize', 32, ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.01, ...%0.001
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.2, ...
    'LearnRateDropPeriod', 30, ...
    'Verbose', 0, ...
    'Plots', 'training-progress', ...
    'ValidationData', {X_test, Y_test}, ...
    'ValidationFrequency', 30, ...
    'ValidationPatience', 5);

% 7. 训练 Transformer 模型
try
    net = trainNetwork(X_train, Y_train, lgraph, options);
catch e
    fprintf('训练失败：%s\n', e.message);
    error('请检查selfAttentionLayer是否可用或数据格式是否正确。');
end

% 9. 预测
% 训练集预测
Y_train_pred_norm = predict(net, X_train);
Y_train_pred = denormalizeData(Y_train_pred_norm, min(pm25_data), max(pm25_data));

% 测试集预测
Y_pred_norm = predict(net, X_test);
Y_pred = denormalizeData(Y_pred_norm, min(pm25_data), max(pm25_data));

% 10. 计算评估指标
% 训练集
y_true_train = pm25_data_2023(look_back + 1:end);  % 真实值
y_pred_train = Y_train_pred;  % 预测值
mean_y_train = mean(y_true_train);
ss_tot_train = sum((y_true_train - mean_y_train).^2);
ss_res_train = sum((y_true_train - y_pred_train).^2);
R2_train = 1 - ss_res_train / ss_tot_train;
rmse_train = sqrt(mean((y_true_train - y_pred_train).^2));
rmse_percent_train = (rmse_train / mean_y_train) * 100;
mae_train = mean(abs(y_true_train - y_pred_train));
mae_percent_train = (mae_train / mean_y_train) * 100;

% 测试集
y_true_test = pm25_data_2024(look_back + 1:end);  % 真实值
y_pred_test = Y_pred;  % 预测值
mean_y_test = mean(y_true_test);
ss_tot_test = sum((y_true_test - mean_y_test).^2);
ss_res_test = sum((y_true_test - y_pred_test).^2);
R2_test = 1 - ss_res_test / ss_tot_test;
rmse_test = sqrt(mean((y_true_test - y_pred_test).^2));
rmse_percent_test = (rmse_test / mean_y_test) * 100;
mae_test = mean(abs(y_true_test - y_pred_test));
mae_percent_test = (mae_test / mean_y_test) * 100;

% 11. 打印评估指标
fprintf('训练集 PM2.5 评估指标：\n');
fprintf('R²: %.4f\n', R2_train);
fprintf('RMSE%%: %.2f%%\n', rmse_percent_train);
fprintf('MAE%%: %.2f%%\n', mae_percent_train);

fprintf('测试集 PM2.5 评估指标：\n');
fprintf('R²: %.4f\n', R2_test);
fprintf('RMSE%%: %.2f%%\n', rmse_percent_test);
fprintf('MAE%%: %.2f%%\n', mae_percent_test);

% 12. 保存评估指标到 Excel
metrics_train = table(R2_train, rmse_percent_train, mae_percent_train, ...
    'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});
metrics_test = table(R2_test, rmse_percent_test, mae_percent_test, ...
    'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});

writetable(metrics_train, 'metrics-multitrans-5P再试试半年1.xlsx', 'Sheet', 'Train Metrics');
writetable(metrics_test, 'metrics-multitrans-5P再试试半年1.xlsx', 'Sheet', 'Test Metrics');

% 13. 保存测试集预测结果
pred_table = table(y_true_test, y_pred_test, ...du 
    'VariableNames', {'True_Value', 'Predicted_Value'});
writetable(pred_table, 'pred-multitrans-5P再试试半年1.xlsx', 'Sheet', 'Predictions');

% % 14. 可视化结果
% figure;
% plot(y_true_test, 'b-', 'LineWidth', 1.5, 'DisplayName', '实际 PM2.5');
% hold on;
% plot(y_pred_test, 'r--', 'LineWidth', 1.5, 'DisplayName', '预测 PM2.5');
% xlabel('样本索引');
% ylabel('PM2.5 浓度 (μg/m³)');
% title('Transformer 多变量模型 PM2.5 预测结果');
% legend('show');
% grid on;grid on;