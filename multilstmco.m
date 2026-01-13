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


data_2024 = readmatrix('每月数据.xlsx','Sheet','9');
pm25_data_2024 = data2024(:,5);  % 2024 年PM2.5数据（测试集）

co_data_2024 = data2024(:,1); %2024 年CO数据（训练集）
no2_data_2024 = data2024(:,2);  % 2024 年NO2数据（训练集）
o3_data_2024 = data2024(:,3);  % 2023 年o3数据（训练集）
so2_data_2024 = data2024(:,4);  % 2023 年so2数据（训练集）
T_data_2024 = data2024(:,6); %2023 年CO数据（训练集）
P_data_2024 = data2024(:,7);  % 2023 年NO2数据（训练集）
Prec_data_2024 = data2024(:,8);  % 2023 年o3数据（训练集）
WS_data_2024 = data2024(:,9);  % 2023 年so2数据（训练集）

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
X_train_factors_norm = co_data_2023_norm;  % 辅助变量归一化
Y_train_pm_norm = pm25_data_2023_norm;          % PM2.5 归一化
X_test_factors_norm = co_data_2024_norm;    % 测试集辅助变量归一化
Y_test_pm_norm = pm25_data_2024_norm;


% 4. 设置滑动窗口大小
look_back = 7;  % 使用过去7天的数据来预测下一天

% 初始化训练数据
num_train_samples = length(Y_train_pm_norm) - look_back;
X_train = cell(num_train_samples, 1);  % 使用 cell 数组存储每个样本的序列
Y_train = zeros(num_train_samples, 1); % 目标值

% 填充训练数据
for i = 1:num_train_samples
    % 每个样本的输入为 [7天 × 3特征]，转置为 [3特征 × 7天]
    X_sample = [Y_train_pm_norm(i:i + look_back - 1)'; ...
                X_train_factors_norm(i:i + look_back - 1, :)'];
    X_train{i} = X_sample;  % 存储到 cell 数组中
    Y_train(i) = Y_train_pm_norm(i + look_back);  % 存储目标值
end

% 准备测试数据
num_test_samples = length(Y_test_pm_norm) - look_back;
X_test = cell(num_test_samples, 1);  % 使用 cell 数组存储测试数据

for i = 1:num_test_samples
    % 每个测试样本为 [3 × 7] 的矩阵
    X_sample = [Y_test_pm_norm(i:i + look_back - 1)'; ...
                X_test_factors_norm(i:i + look_back - 1, :)'];
    X_test{i} = X_sample;
end


% 5. 定义 LSTM 网络结构
inputSize = 2;  % 输入的特征数（PM2.5 + 4个辅助变量）
numHiddenUnits = 100;  % 隐藏单元数量
outputSize = 1;  % 输出 PM2.5

layers = [ ...
    sequenceInputLayer(inputSize)               % 输入层
    lstmLayer(numHiddenUnits, 'OutputMode', 'last')  % LSTM 层
    dropoutLayer(0.1)  % 添加 Dropout
    fullyConnectedLayer(outputSize)             % 全连接层
    regressionLayer];                           % 回归层

% 6. 设置训练参数
options = trainingOptions('adam', ...%原来的
    'MaxEpochs', 100, ...
    'MiniBatchSize', 32, ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.001, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.2, ...
    'LearnRateDropPeriod', 10, ...
    'Verbose', 0, ...
    'Plots', 'none');
% options = trainingOptions('adam', ...
%     'MaxEpochs', 100, ... % 从350减少到250
%     'MiniBatchSize', 24, ... % 从32减少到24
%     'InitialLearnRate', 0.0003, ... % 从0.0005降低到0.0003
%     'LearnRateSchedule', 'piecewise', ...
%     'LearnRateDropFactor', 0.6, ... % 从0.5增加到0.6
%     'LearnRateDropPeriod', 15, ... % 从20减少到15
%     'ValidationFrequency', 30, ...
%     'Verbose', 0, ...
%     'Plots', 'training-progress', ...
%     'Shuffle', 'every-epoch', ...
%     'L2Regularization', 0.0005, ... % 从0.002大幅降低
%     'GradientThreshold', 1);


% 7. 训练 LSTM 模型
 net = trainNetwork(X_train, Y_train, layers, options);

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



% % 12. 保存所有结果到同一个Excel文件的不同sheet
% output_filename = 'multiLSTM_CO一年.xlsx';  % 定义统一的输出文件名
% 
% % 创建训练集评估指标表格
% metrics_train = table(R2_train, rmse_percent_train, mae_percent_train, ...
%     'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});
% 
% % 创建测试集评估指标表格
% metrics_test = table(R2_test, rmse_percent_test, mae_percent_test, ...
%     'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});
% 
% % 创建测试集预测结果表格
% pred_table = table(y_true_test, y_pred_test, ...
%     'VariableNames', {'True_Value', 'Predicted_Value'});
% 

% 保存评估指标到 Excel
metrics_train = table(R2_train, rmse_percent_train, mae_percent_train, ...
    'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});
metrics_test = table(R2_test, rmse_percent_test, mae_percent_test, ...
    'VariableNames', {'R2', 'RMSE_percent', 'MAE_percent'});

outputFile = 'predic-multiLSTM-CO24.9表格里面再调整.xlsx';  % 保存到同一个 Excel 文件中

writetable(metrics_train, outputFile, 'Sheet', 'Train Metrics');
writetable(metrics_test, outputFile, 'Sheet', 'Test Metrics');

% 保存测试集预测结果
pred_table = table(y_true_test, y_pred_test, ...
    'VariableNames', {'True_Value', 'Predicted_Value'});
writetable(pred_table, outputFile, 'Sheet', 'Predictions');
