%% Самостійна робота. Тема 19: прогнозування ціни акцій моделями ARIMA і LSTM
% Дані: щоденні ціни закриття акцій Apple (AAPL), лютий 2015 - лютий 2017.
% Порівнюються наївна модель, ARIMA(p,1,q) та рекурентна нейромережа LSTM.

clear; clc; close all;
set(0, 'DefaultFigureVisible', 'off');
rng(19);

baseDir = fileparts(mfilename('fullpath'));
if isempty(baseDir), baseDir = pwd; end
figDir = fullfile(baseDir, 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
outFile = fullfile(baseDir, 'output.txt');
if exist(outFile, 'file'), delete(outFile); end
diary(outFile);

%% 1. Завантаження та аналіз даних
T = readtable(fullfile(baseDir, 'AAPL.csv'), 'VariableNamingRule', 'preserve');
dates = datetime(T.Date);
y = T.('AAPL.Close');
y = y(:);
n = numel(y);
fprintf('Кількість спостережень: %d\n', n);
fprintf('Період: %s - %s\n', string(dates(1), 'yyyy-MM-dd'), string(dates(end), 'yyyy-MM-dd'));
fprintf('Ціна закриття: min = %.2f, max = %.2f, mean = %.2f, std = %.2f\n', ...
    min(y), max(y), mean(y), std(y));

% Хронологічний поділ 80/20
nTrain = round(0.8 * n);
nTest = n - nTrain;
yTrain = y(1:nTrain);
yTest = y(nTrain+1:end);
dTrain = dates(1:nTrain);
dTest = dates(nTrain+1:end);
fprintf('Навчальна частина: %d днів (%s - %s)\n', nTrain, ...
    string(dTrain(1), 'yyyy-MM-dd'), string(dTrain(end), 'yyyy-MM-dd'));
fprintf('Тестова частина: %d днів (%s - %s)\n', nTest, ...
    string(dTest(1), 'yyyy-MM-dd'), string(dTest(end), 'yyyy-MM-dd'));

fig1 = figure('Position', [100 100 1000 420]);
plot(dTrain, yTrain, 'b-', 'LineWidth', 1.2); hold on;
plot(dTest, yTest, 'r-', 'LineWidth', 1.2);
grid on; xlabel('Дата'); ylabel('Ціна закриття, $');
legend('Навчальна частина', 'Тестова частина', 'Location', 'best');
title('Ціна закриття акцій Apple (AAPL)');
exportgraphics(fig1, fullfile(figDir, 'fig1_data.png'), 'Resolution', 150);

% Логарифмічні доходності
r = diff(log(y));
fprintf('Логарифмічні доходності: mean = %.5f, std = %.5f\n', mean(r), std(r));

fig2 = figure('Position', [100 100 1000 750]);
subplot(3, 1, 1);
plot(dates(2:end), r, 'k-'); grid on;
xlabel('Дата'); ylabel('r_t'); title('Логарифмічні доходності');
subplot(3, 1, 2);
autocorr(y, 'NumLags', 30); title('АКФ ціни закриття');
subplot(3, 1, 3);
autocorr(r, 'NumLags', 30); title('АКФ логарифмічних доходностей');
exportgraphics(fig2, fullfile(figDir, 'fig2_returns_acf.png'), 'Resolution', 150);

% Тест Дікі-Фуллера на стаціонарність
[h0, p0] = adftest(yTrain);
[h1, p1] = adftest(diff(yTrain));
fprintf('\nADF-тест для ціни: h = %d, p = %.4f\n', h0, p0);
fprintf('ADF-тест для перших різниць: h = %d, p = %.4f\n', h1, p1);
fprintf('(h = 1 означає стаціонарність; тому d = 1 у моделі ARIMA)\n');

%% 2. Наївна модель: прогноз = ціна попереднього дня
pred_naive = y(nTrain:n-1);

%% 3. ARIMA(p,1,q)
maxP = 3; maxQ = 3;
AIC = nan(maxP+1, maxQ+1);
models = cell(maxP+1, maxQ+1);
for p = 0:maxP
    for q = 0:maxQ
        try
            [Est, ~, logL] = estimate(arima(p, 1, q), yTrain, 'Display', 'off');
            AIC(p+1, q+1) = aicbic(logL, p + q + 2);
            models{p+1, q+1} = Est;
        catch ME
            fprintf('ARIMA(%d,1,%d) не оцінено: %s\n', p, q, ME.message);
        end
    end
end
AICtab = array2table(AIC, 'VariableNames', compose('q=%d', 0:maxQ), ...
    'RowNames', compose('p=%d', 0:maxP));
disp(' '); disp('Значення AIC для моделей ARIMA(p,1,q):');
disp(AICtab);
[~, iBest] = min(AIC(:));
[pi_, qi_] = ind2sub(size(AIC), iBest);
pBest = pi_ - 1; qBest = qi_ - 1;
bestMdl = models{pi_, qi_};
fprintf('Найкраща модель за AIC: ARIMA(%d,1,%d), AIC = %.2f\n', pBest, qBest, AIC(iBest));
summarize(bestMdl);

% Залишки моделі
res = infer(bestMdl, yTrain);
fig3 = figure('Position', [100 100 1000 600]);
subplot(2, 1, 1);
plot(dTrain, res, 'b-'); grid on;
xlabel('Дата'); ylabel('Залишок'); title(sprintf('Залишки ARIMA(%d,1,%d)', pBest, qBest));
subplot(2, 1, 2);
autocorr(res, 'NumLags', 30); title('АКФ залишків');
exportgraphics(fig3, fullfile(figDir, 'fig3_arima_residuals.png'), 'Resolution', 150);

% Прогноз на один крок уперед з фактичною історією (параметри фіксовані)
pred_arima1 = zeros(nTest, 1);
for t = 1:nTest
    pred_arima1(t) = forecast(bestMdl, 1, y(1:nTrain+t-1));
end
% Багатокроковий прогноз на весь тестовий горизонт
[pred_arimaM, mseM] = forecast(bestMdl, nTest, yTrain);
loM = pred_arimaM - 1.96 * sqrt(mseM);
hiM = pred_arimaM + 1.96 * sqrt(mseM);

fig4 = figure('Position', [100 100 1000 480]);
plot(dTrain(end-59:end), yTrain(end-59:end), 'b-', 'LineWidth', 1.2); hold on;
plot(dTest, yTest, 'k-', 'LineWidth', 1.5);
plot(dTest, pred_arima1, 'r-', 'LineWidth', 1.1);
plot(dTest, pred_arimaM, 'm--', 'LineWidth', 1.3);
plot(dTest, loM, 'm:', dTest, hiM, 'm:', 'LineWidth', 1);
grid on; xlabel('Дата'); ylabel('Ціна закриття, $');
legend('Навчальні дані (60 днів)', 'Фактичні тестові', 'Прогноз на 1 крок', ...
    'Багатокроковий прогноз', '95% інтервал', 'Location', 'best');
title(sprintf('Прогноз ARIMA(%d,1,%d)', pBest, qBest));
exportgraphics(fig4, fullfile(figDir, 'fig4_arima_forecast.png'), 'Resolution', 150);

%% 4. LSTM
W = 20;
mu = mean(yTrain); sd = std(yTrain);
z = (y - mu) / sd;

% Навчальні вікна лише з навчальної частини
nWin = nTrain - W;
Xall = cell(nWin, 1); Yall = zeros(nWin, 1);
for i = 1:nWin
    Xall{i} = z(i:i+W-1);   % послідовність 20x1 (час x канал), як вимагає trainnet
    Yall(i) = z(i+W);
end
nVal = 41;
Xtr = Xall(1:end-nVal); Ytr = Yall(1:end-nVal);
Xval = Xall(end-nVal+1:end); Yval = Yall(end-nVal+1:end);
fprintf('\nLSTM: вікно W = %d, навчальних вікон = %d, валідаційних = %d\n', W, numel(Xtr), nVal);

% Тестові входи: вікна, що закінчуються напередодні кожного тестового дня
Xtest = cell(nTest, 1);
for t = 1:nTest
    idx = nTrain + t;
    Xtest{t} = z(idx-W:idx-1);
end

layers = [
    sequenceInputLayer(1)
    lstmLayer(64, 'OutputMode', 'sequence')
    dropoutLayer(0.2)
    lstmLayer(32, 'OutputMode', 'last')
    fullyConnectedLayer(1)];

opts = trainingOptions('adam', ...
    'MaxEpochs', 150, 'MiniBatchSize', 32, 'InitialLearnRate', 0.005, ...
    'LearnRateSchedule', 'piecewise', 'LearnRateDropPeriod', 75, 'LearnRateDropFactor', 0.2, ...
    'Shuffle', 'every-epoch', 'ValidationData', {Xval, Yval}, ...
    'Verbose', false, 'Plots', 'none');

tic;
[netL, infoL] = trainnet(Xtr, Ytr, layers, 'mse', opts);
timeL = toc;
fprintf('Час навчання LSTM: %.1f с\n', timeL);

th = infoL.TrainingHistory;
vh = infoL.ValidationHistory;
% назви стовпців втрат залежать від версії MATLAB
tLoss = th.(th.Properties.VariableNames{find(contains(th.Properties.VariableNames, 'Loss'), 1)});
vLoss = vh.(vh.Properties.VariableNames{find(contains(vh.Properties.VariableNames, 'Loss'), 1)});
ok = ~isnan(vLoss);
vIt = vh.Iteration(ok); vLoss = vLoss(ok);
fprintf('Кінцеві втрати: навчання = %.5f, валідація = %.5f\n', tLoss(end), vLoss(end));
fig5 = figure('Position', [100 100 1000 420]);
semilogy(th.Iteration, tLoss, 'b-'); hold on;
semilogy(vIt, vLoss, 'r-o', 'MarkerSize', 3);
grid on; xlabel('Ітерація'); ylabel('MSE (нормовані дані)');
legend('Навчання', 'Валідація', 'Location', 'best');
title('Навчання мережі LSTM');
exportgraphics(fig5, fullfile(figDir, 'fig5_lstm_training.png'), 'Resolution', 150);

% Прогноз на один крок уперед
zp = minibatchpredict(netL, Xtest);
pred_lstm1 = double(zp(:)) * sd + mu;

% Рекурсивний багатокроковий прогноз
hist = z(1:nTrain);
pred_lstmM = zeros(nTest, 1);
for t = 1:nTest
    zn = minibatchpredict(netL, {hist(end-W+1:end)});
    zn = double(zn);
    hist(end+1) = zn; %#ok<AGROW>
    pred_lstmM(t) = zn * sd + mu;
end

fig6 = figure('Position', [100 100 1000 480]);
plot(dTrain(end-59:end), yTrain(end-59:end), 'b-', 'LineWidth', 1.2); hold on;
plot(dTest, yTest, 'k-', 'LineWidth', 1.5);
plot(dTest, pred_lstm1, 'g-', 'LineWidth', 1.1);
plot(dTest, pred_lstmM, 'g--', 'LineWidth', 1.3);
grid on; xlabel('Дата'); ylabel('Ціна закриття, $');
legend('Навчальні дані (60 днів)', 'Фактичні тестові', 'Прогноз на 1 крок', ...
    'Рекурсивний багатокроковий прогноз', 'Location', 'best');
title('Прогноз LSTM');
exportgraphics(fig6, fullfile(figDir, 'fig6_lstm_forecast.png'), 'Resolution', 150);

%% 5. Порівняння моделей
prev = y(nTrain:n-1);
P = [pred_naive, pred_arima1, pred_lstm1, pred_arimaM, pred_lstmM];
arimaName = sprintf('ARIMA_%d_1_%d', pBest, qBest);
names = {'Naive_1step', [arimaName '_1step'], 'LSTM_1step', [arimaName '_multistep'], 'LSTM_multistep'};
RMSE = zeros(5, 1); MAE = RMSE; MAPE = RMSE; DirAcc = RMSE;
for k = 1:5
    e = yTest - P(:, k);
    RMSE(k) = sqrt(mean(e.^2));
    MAE(k) = mean(abs(e));
    MAPE(k) = 100 * mean(abs(e ./ yTest));
    DirAcc(k) = 100 * mean(sign(P(:, k) - prev) == sign(yTest - prev));
end
cmp = table(RMSE, MAE, MAPE, DirAcc, 'RowNames', names, ...
    'VariableNames', {'RMSE', 'MAE', 'MAPE_pct', 'DirectionAcc_pct'});
disp(' '); disp('Порівняння моделей на тестовій частині:');
disp(cmp);
fprintf('Примітка: наївна модель прогнозує нульову зміну, тому її точність напрямку близька до 0%% (збіг лише у дні без зміни ціни).\n');
writetable(cmp, fullfile(baseDir, 'comparison.csv'), 'WriteRowNames', true);

fig7 = figure('Position', [100 100 1000 700]);
subplot(2, 1, 1);
plot(dTest, yTest, 'k-', 'LineWidth', 1.6); hold on;
plot(dTest, pred_naive, 'b-', dTest, pred_arima1, 'r-', dTest, pred_lstm1, 'g-');
grid on; ylabel('Ціна, $');
legend('Фактична', 'Наївна', strrep(arimaName, '_', ','), 'LSTM', 'Location', 'best');
title('Прогнози на один крок уперед');
subplot(2, 1, 2);
plot(dTest, yTest - pred_naive, 'b-', dTest, yTest - pred_arima1, 'r-', dTest, yTest - pred_lstm1, 'g-');
yline(0, 'k:'); grid on; xlabel('Дата'); ylabel('Помилка, $');
legend('Наївна', strrep(arimaName, '_', ','), 'LSTM', 'Location', 'best');
title('Помилки прогнозів');
exportgraphics(fig7, fullfile(figDir, 'fig7_comparison.png'), 'Resolution', 150);

fig8 = figure('Position', [100 100 900 450]);
b = bar(categorical(strrep(names, '_', ' '), strrep(names, '_', ' ')), RMSE);
b.FaceColor = [0.3 0.5 0.8];
text(1:5, RMSE, compose('%.2f', RMSE), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
grid on; ylabel('RMSE, $');
title('RMSE моделей на тестовій частині');
exportgraphics(fig8, fullfile(figDir, 'fig8_rmse.png'), 'Resolution', 150);

diary off;
