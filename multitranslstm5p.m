% 1. 加载数据
data2023 = readmatrix('2023年数据.xlsx');
pm25_data_2023 = data2023(:,5);  % 2023 年PM2.5数据（训练集）
co_data_2023 = data2023(:,1); % 2023 年CO数据
no2_data_2023 = data2023(:,2);  % 2023 年NO2数据
o3_data_2023 = data2023(:,3);  % 2023 年O3数据
so2_data_2023 = data2023(:,4);  % 2023 年SO2数据
T_data_2023 = data2023(:,6); % 2023 年温度数据
P_data_2023 = data2023(:,7);  % 2023 年气压数据
Prec_data_2023 = data2023(:,8);  % 2023 年降水量数据
WS_data_2023 = data2023(:,9);  % 2023 年风速数据

data2024 = readmatrix('2024一年.xlsx');
pm25_data_2024 = data2024(:,5);  % 2024 年PM2.5数据（测试集）
co_data_2024 = data2024(:,1); % 2024 年CO数据
no2_data_2024 = data2024(:,2);  % 2024 年NO2数据
o3_data_2024 = data2024(:,3);  % 2024 年O3数据
so2_data_2024 = data2024(:,4);  % 2024 年SO2数据
T_data_2024 = data2024(:,6); % 2024 年温度数据
P_data_2024 = data2024(:,7);  % 2024 年气压数据
Prec_data_2024 = data2024(:,8);  % 2024 年降水量数据
WS_data_2024 = data2024(:,9);  % 2024 年风速数据

% 2. 归一化处理
pm25_data = [pm25_data_2023; pm25_data_2024];
co_data = [co_data_2023; co_data_2024];
no2_data = [no2_data_2023; no2_data_2024];
o3_data = [o3_data_2023; o3_data_2024];
so2_data = [so2_data_2023; so2_data_2024];
T_data = [T_data_2023; T_data_2024];
P_data = [P_data_2023; P_data_2024];
Prec_data = [Prec_data_2023; Prec_data_2024];
WS_data = [WS_data_2023; WS_data_2024];

% 自定义归一化函数（与LSTM代码一致）
normalizeData = @(x, min_x, max_x) (x - min_x) / (max_x - min_x);
denormalizeData = @(x_norm, min_x, max_x) x_norm * (max_x - min_x) + min_x;

pm25_data_2023_norm = normalizeData(pm25_data_2023, min(pm25_data), max(pm25_data));
pm25_data_2024_norm = normalizeData(pm25_data_2024, min(pm25_data), max(pm25_data));
co_data_2023_norm = normalizeData(co_data_2023, min(co_data), max(co_data));
co_data_2024_norm = normalizeData(co_data_2024, min(co_data), max(co_data));
no2_data_2023_norm = normalizeData(no2_data_2023, min(no2_data), max(no2_data));
no2_data_2024_norm = normalizeData(no2_data_2024, min(no2_data), max(no2_data));
o3_data_2023_norm = normalizeData(o3_data_2023, min(o3_data), max(o3_data));
o3_data_2024_norm = normalizeData(o3_data_2024, min(o3_data), max(o3_data));
so2_data_2023_norm = normalizeData(so2_data_2023, min(so2_data), max(so2_data));
so2_data_2024_norm = normalizeData(so2_data_2024, min(so2_data), max(so2_data));
T_data_2023_norm = normalizeData(T_data_2023, min(T_data), max(T_data));
T_data_2024_norm = normalizeData(T_data_2024, min(T_data), max(T_data));
P_data_2023_norm = normalizeData(P_data_2023, min(P_data), max(P_data));
P_data_2024_norm = normalizeData(P_data_2024, min(P_data), max(P_data));
Prec_data_2023_norm = normalizeData(Prec_data_2023, min(Prec_data), max(Prec_data));
Prec_data_2024_norm = normalizeData(Prec_data_2024, min(Prec_data), max(Prec_data));
WS_data_2023_norm = normalizeData(WS_data_2023, min(WS_data), max(WS_data));
WS_data_2024_norm = normalizeData(WS_data_2024, min(WS_data), max(WS_data));

% 3. 提取标准化的训练和测试数据
X_train_factors_norm = [co_data_2023_norm, no2_data_2023_norm, o3_data_2023_norm, so2_data_2023_norm];
Y_train_pm_norm = pm25_data_2023_norm;
X_test_factors_norm = [co_data_2024_norm, no2_data_2024_norm, o3_data_2024_norm, so2_data_2024_norm];
Y_test_pm_norm = pm25_data_2024_norm;

% 4. 设置滑动窗口大小
look_back = 7;  % 使用过去7天的数据
num_train_samples = length(Y_train_pm_norm) - look_back;
X_train = cell(num_train_samples, 1);
Y_train = zeros(num_train_samples, 1);

for i = 1:num_train_samples
    X_sample = [Y_train_pm_norm(i:i + look_back - 1)'; X_train_factors_norm(i:i + look_back - 1, :)'];
    X_train{i} = X_sample; % 形状为 (9, 7)
    Y_train(i) = Y_train_pm_norm(i + look_back);
end

num_test_samples = length(Y_test_pm_norm) - look_back;
X_test = cell(num_test_samples, 1);
Y_test = zeros(num_test_samples, 1);

for i = 1:num_test_samples
    X_sample = [Y_test_pm_norm(i:i + look_back - 1)'; X_test_factors_norm(i:i + look_back - 1, :)'];
    X_test{i} = X_sample;
    Y_test(i) = Y_test_pm_norm(i + look_back);
end

% 5. 定义 Transformer-LSTM 网络结构
num_features = 5; % PM2.5 + 8 辅助变量
numChannels = num_features;
maxPosition = 200;
numHeads = 12;%原来是8，计算注意力权重，改为和5m一样是12
numKeyChannels = numHeads * 64;

layers = [
    sequenceInputLayer(numChannels, "Name", "input")
    positionEmbeddingLayer(numChannels, maxPosition, "Name", "pos-emb")
    additionLayer(2, "Name", "add-pos")
    layerNormalizationLayer("Name", "norm-1")
    selfAttentionLayer(numHeads, numKeyChannels, 'AttentionMask', 'causal', "Name", "self-attn-1")
    additionLayer(2, "Name", "add-attn-1")
    layerNormalizationLayer("Name", "norm-2")
    selfAttentionLayer(numHeads, numKeyChannels, 'AttentionMask', 'causal', "Name", "self-attn-2")
    additionLayer(2, "Name", "add-attn-2")
    layerNormalizationLayer("Name", "norm-3")
    lstmLayer(150, 'OutputMode', 'last', "Name", "lstm")
    dropoutLayer(0.2, "Name", "dropout")
    fullyConnectedLayer(1, "Name", "fc")
    regressionLayer("Name", "regression")
];

lgraph = layerGraph(layers);
lgraph = connectLayers(lgraph, "input", "add-pos/in2");
lgraph = connectLayers(lgraph, "add-pos", "add-attn-1/in2");
lgraph = connectLayers(lgraph, "norm-1", "add-attn-2/in2");

% 6. 设置训练参数
options = trainingOptions('adam', ...
    'MaxEpochs', 500, ...
    'MiniBatchSize', 64, ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.001, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.1, ...
    'LearnRateDropPeriod', 50, ...
    'L2Regularization', 0.0001, ...
    'ValidationData', {X_test, Y_test}, ...
    'ValidationFrequency', 30, ...
    'ValidationPatience', 5, ...
    'Verbose', 1, ...
    'Plots', 'training-progress');

% 7. 训练网络
try
    net = trainNetwork(X_train, Y_train, lgraph, options);
catch e
    fprintf('训练失败：%s\n', e.message);
    error('请检查selfAttentionLayer是否可用或数据格式是否正确。');
end

% 8. 预测
Y_train_pred_norm = predict(net, X_train);
Y_train_pred = denormalizeData(Y_train_pred_norm, min(pm25_data), max(pm25_data));
Y_test_pred_norm = predict(net, X_test);
Y_test_pred = denormalizeData(Y_test_pred_norm, min(pm25_data), max(pm25_data));

% 9. 计算评估指标
y_true_train = pm25_data_2023(look_back + 1:end);
y_pred_train = Y_train_pred;
mean_y_train = mean(y_true_train);
ss_tot_train = sum((y_true_train - mean_y_train).^2);
ss_res_train = sum((y_true_train - y_pred_train).^2);
R2_train = 1 - ss_res_train / ss_tot_train;
rmse_train = sqrt(mean((y_true_train - y_pred_train).^2));
rmse_percent_train = (rmse_train / mean_y_train) * 100;
mae_train = mean(abs(y_true_train - y_pred_train));
mae_percent_train = (mae_train / mean_y_train) * 100;

y_true_test = pm25_data_2024(look_back + 1:end);
y_pred_test = Y_test_pred;
mean_y_test = mean(y_true_test);
ss_tot_test = sum((y_true_test - mean_y_test).^2);
ss_res_test = sum((y_true_test - y_pred_test).^2);
R2_test = 1 - ss_res_test / ss_tot_test;
rmse_test = sqrt(mean((y_true_test - y_pred_test).^2));
rmse_percent_test = (rmse_test / mean_y_test) * 100;
mae_test = mean(abs(y_true_test - y_pred_test));
mae_percent_test = (mae_test / mean_y_test) * 100;

% 10. 打印评估指标
fprintf('训练集 PM2.5 评估指标：\n');
fprintf('R²: %.4f\n', R2_train);
fprintf('RMSE%%: %.2f%%\n', rmse_percent_train);
fprintf('MAE%%: %.2f%%\n', mae_percent_train);
fprintf('测试集 PM2.5 评估指标：\n');
fprintf('R²: %.4f\n', R2_test);
fprintf('RMSE%%: %.2f%%\n', rmse_percent_test);
fprintf('MAE%%: %.2f%%\n', mae_percent_test);

% % 11. 保存评估指标到 Excel
% metrics_train = table(R2_train, rmse_percent_train, mae_percent_train, ...
%     'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});
% metrics_test = table(R2_test, rmse_percent_test, mae_percent_test, ...
%     'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});
% writetable(metrics_train, 'metrics-translstm-5P季度4.xlsx', 'Sheet', 'Train Metrics');
% writetable(metrics_test, 'metrics-translstm-5P季度4.xlsx', 'Sheet', 'Test Metrics');
% 
% % 12. 保存测试集预测结果
% pred_table = table(y_true_test, y_pred_test, ...
%     'VariableNames', {'True_Value', 'Predicted_Value'});
% writetable(pred_table, 'pred-translstm-5P季度4.xlsx', 'Sheet', 'Predictions');

% % 13. 可视化结果
% figure;
% plot(y_true_test, 'b-', 'LineWidth', 1.5, 'DisplayName', '实际PM2.5');
% hold on;
% plot(y_pred_test, 'r--', 'LineWidth', 1.5, 'DisplayName', '预测PM2.5');
% xlabel('样本索引');
% ylabel('PM2.5浓度 (μg/m³)');
% title('Transformer-LSTM多变量模型PM2.5预测结果');
% legend('show');
% grid on;