% 1. 加载数据
data2023 = readmatrix('2023年数据.xlsx');
pm25_data_2023 = data2023(:,5);  % 2023 年PM2.5数据（训练集）

co_data_2023 = data2023(:,1); %2023 年CO数据（训练集）
no2_data_2023 = data2023(:,2);  % 2023 年NO2数据（训练集）
o3_data_2023 = data2023(:,3);  % 2023 年o3数据（训练集）
so2_data_2023 = data2023(:,4);  % 2023 年so2数据（训练集）
T_data_2023 = data2023(:,6); %2023 年CO数据（训练集）
P_data_2023 = data2023(:,7);  % 2023 年NO2数据（训练集）
Prec_data_2023 = data2023(:,8);  % 2023 年o3数据（训练集）
WS_data_2023 = data2023(:,9);  % 2023 年so2数据（训练集）


data2024 = readmatrix('2024半年.xlsx','Sheet','2nd half year');
pm25_data_2024 = data2024(:,5);  % 2024 年PM2.5数据（测试集）

co_data_2024 = data2024(:,1); %2024 年CO数据（训练集）
no2_data_2024 = data2024(:,2);  % 2024 年NO2数据（训练集）
o3_data_2024 = data2024(:,3);  % 2023 年o3数据（训练集）
so2_data_2024 = data2024(:,4);  % 2023 年so2数据（训练集）
T_data_2024 = data2024(:,6); %2023 年CO数据（训练集）
P_data_2024 = data2024(:,7);  % 2023 年NO2数据（训练集）
Prec_data_2024 = data2024(:,8);  % 2023 年o3数据（训练集）
WS_data_2024 = data2024(:,9);  % 2023 年so2数据（训练集）
function X_normalized = normalizeData(X,X_min, X_max)

    % Apply the normalization formula
    X_normalized = (X - X_min) / (X_max - X_min);
end
% 2. 归一化处理
pm25_data=[pm25_data_2023;pm25_data_2024];
co_data=[co_data_2023;co_data_2024];
no2_data=[no2_data_2023;no2_data_2024];
o3_data=[o3_data_2023;o3_data_2024];
so2_data=[so2_data_2023;so2_data_2024];
T_data=[T_data_2023;T_data_2024];
P_data=[P_data_2023;P_data_2024];
Prec_data=[Prec_data_2023;Prec_data_2024];
WS_data=[WS_data_2023;WS_data_2024];

pm25_data_2023_norm = normalizeData(pm25_data_2023,min(pm25_data),max(pm25_data));
pm25_data_2024_norm = normalizeData(pm25_data_2024,min(pm25_data),max(pm25_data));

co_data_2023_norm = normalizeData(co_data_2023,min(co_data),max(co_data));
no2_data_2023_norm = normalizeData(no2_data_2023,min(no2_data),max(no2_data));
o3_data_2023_norm = normalizeData(o3_data_2023,min(o3_data),max(o3_data));
so2_data_2023_norm = normalizeData(so2_data_2023,min(so2_data),max(so2_data));
T_data_2023_norm = normalizeData(T_data_2023,min(T_data),max(T_data)); 
P_data_2023_norm = normalizeData(P_data_2023,min(P_data),max(P_data)); 
Prec_data_2023_norm = normalizeData(Prec_data_2023,min(Prec_data),max(Prec_data)); 
WS_data_2023_norm = normalizeData(WS_data_2023,min(WS_data),max(WS_data)); 

co_data_2024_norm = normalizeData(co_data_2024,min(co_data),max(co_data)); 
no2_data_2024_norm = normalizeData(no2_data_2024,min(no2_data),max(no2_data)); 
o3_data_2024_norm = normalizeData(o3_data_2024,min(o3_data),max(o3_data)); 
so2_data_2024_norm = normalizeData(so2_data_2024,min(so2_data),max(so2_data)); 
T_data_2024_norm = normalizeData(T_data_2024,min(T_data),max(T_data));
P_data_2024_norm = normalizeData(P_data_2024,min(P_data),max(P_data)); 
Prec_data_2024_norm = normalizeData(Prec_data_2024,min(Prec_data),max(Prec_data)); 
WS_data_2024_norm = normalizeData(WS_data_2024,min(WS_data),max(WS_data)); 


% 3. 提取标准化的训练和测试数据（从第一行开始）
X_train_factors_norm = [co_data_2023_norm,no2_data_2023_norm];  % 辅助变量归一化
Y_train_pm_norm = pm25_data_2023_norm;          % PM2.5 归一化
X_test_factors_norm = [co_data_2024_norm,no2_data_2024_norm];    % 测试集辅助变量归一化
Y_test_pm_norm = pm25_data_2024_norm;

% 4. 创建带有 7 天窗口的序列
lookback = 7;
num_train_samples = length(Y_train_pm_norm) - lookback;
X_train_seq = cell(num_train_samples, 1);
Y_train_seq = zeros(num_train_samples, 1);

for i = 1:num_train_samples
    X_sample = [Y_train_pm_norm(i:i + lookback - 1)'; ...  % 历史 PM2.5
                X_train_factors_norm(i:i + lookback - 1, :)'];  % 历史气象因子
    X_train_seq{i} = X_sample;  % [5 特征 × 7 天]
    Y_train_seq(i) = Y_train_pm_norm(i + lookback);  % 下一天的 PM2.5
end

num_test_samples = length(Y_test_pm_norm) - lookback;
X_test_seq = cell(num_test_samples, 1);
Y_test_seq = zeros(num_test_samples, 1);

for i = 1:num_test_samples
    X_sample = [Y_test_pm_norm(i:i + lookback - 1)'; ...
                X_test_factors_norm(i:i + lookback - 1, :)'];
    X_test_seq{i} = X_sample;
    Y_test_seq(i) = Y_test_pm_norm(i + lookback);
end

% 5. 定义 CNN-LSTM 网络
inputSize = size(X_train_seq{1}, 1);  % 特征数（PM2.5 + 4 个气象因子 = 5）
numFilters = 16;
filterSize = [3, 1];
numHiddenUnits = 100;
outputSize = 1;

layers = [ ...
    sequenceInputLayer([inputSize lookback])
    convolution2dLayer(filterSize, numFilters, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    flattenLayer
    lstmLayer(numHiddenUnits, 'OutputMode', 'last')
    fullyConnectedLayer(outputSize)
    regressionLayer];

% 6. 设置训练参数
options = trainingOptions('adam', ...
    'MaxEpochs', 150, ...
    'MiniBatchSize', 32, ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.001, ...
    'LearnRateSchedule', 'piecewise', ...
    'L2Regularization', 0.005, ...
    'LearnRateDropFactor', 0.2, ...
    'LearnRateDropPeriod', 20, ...
    'Verbose', 0, ...
    'Plots', 'training-progress');

% 7. 训练 CNN-LSTM 模型
net = trainNetwork(X_train_seq, Y_train_seq, layers, options);

% 8. 预测
Y_train_pred_norm = predict(net, X_train_seq);
Y_train_pred = denormalizeData(Y_train_pred_norm, min(pm25_data), max(pm25_data));
Y_test_pred_norm = predict(net, X_test_seq);
Y_test_pred = denormalizeData(Y_test_pred_norm, min(pm25_data), max(pm25_data));

% 9. 计算评估指标
% 训练集
y_true_train = pm25_data_2023(lookback + 1:end);
y_pred_train = Y_train_pred;
mean_y_train = mean(y_true_train);
ss_tot_train = sum((y_true_train - mean_y_train).^2);
ss_res_train = sum((y_true_train - y_pred_train).^2);
R2_train = 1 - ss_res_train / ss_tot_train;
rmse_train = sqrt(mean((y_true_train - y_pred_train).^2));
rmse_percent_train = (rmse_train / mean_y_train) * 100;
mae_train = mean(abs(y_true_train - y_pred_train));
mae_percent_train = (mae_train / mean_y_train) * 100;

% 测试集
y_true_test = pm25_data_2024(lookback + 1:end);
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

% 11. 保存评估指标到 Excel
metrics_train = table(R2_train, rmse_percent_train, mae_percent_train, ...
    'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});
metrics_test = table(R2_test, rmse_percent_test, mae_percent_test, ...
    'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});

writetable(metrics_train, 'metrics-multicnnlstm-CONO半年2表格里面再调试.xlsx', 'Sheet', 'Train Metrics');
writetable(metrics_test, 'metrics-multicnnlstm-CONO半年2表格里面再调试.xlsx', 'Sheet', 'Test Metrics');

% 12. 保存测试集预测结果
pred_table = table(y_true_test, y_pred_test, ...
    'VariableNames', {'True_Value', 'Predicted_Value'});
writetable(pred_table, 'pred-multicnnlstm-CONO半年2表格里面再调试.xlsx', 'Sheet', 'Predictions');

% % 13. 可视化测试集预测结果
% figure;
% plot(y_true_test, 'b-', 'LineWidth', 1.5, 'DisplayName', '真实值');
% hold on;
% plot(y_pred_test, 'r--', 'LineWidth', 1.5, 'DisplayName', '预测值');
% xlabel('时间步');
% ylabel('PM2.5 浓度');
% title('测试集 PM2.5 预测 vs 真实值');
% legend;
% grid on;

