# Benchmark helpers are optional; ordinary forecasting must work without them.
try:
    from utils.perf_measurement import PerformanceRecorder
except ModuleNotFoundError as exc:
    if exc.name != 'utils.perf_measurement':
        raise
    PerformanceRecorder = None
try:
    from utils.benchmark_statistics import save_evaluation
except ModuleNotFoundError as exc:
    if exc.name != 'utils.benchmark_statistics':
        raise
    save_evaluation = None
import math
import torch.nn.functional as F

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler
import os
import time
import warnings
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single

warnings.filterwarnings('ignore')

class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model](self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(
            self.model.parameters(),
            lr=self.args.learning_rate,
            # weight_decay=self.args.weight_decay,
        )
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()

        return criterion
 

    def _training_loss(self, x, xm, decoder, ym, target, criterion):
        module = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if getattr(module, 'supports_source_training', False):
            losses = self.model(x, xm, decoder, ym, target=target)
            self._last_source_losses = {key: value.detach().mean().item() for key, value in losses.items()}
            return losses['loss'].mean()
        output = self.model(x, xm, decoder, ym)
        f_dim = -1 if self.args.features == 'MS' else 0
        return criterion(output[:, -self.args.pred_len:, f_dim:], target[:, :, f_dim:])

    def _calibrate_sources(self, val_loader):
        module = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if getattr(module, 'source_stage', 0) != 4:
            return
        previous = self.model.training
        self.model.eval()
        total, count = None, 0
        with torch.no_grad():
            # Read validation histories only; future labels cannot affect selection.
            for batch_x, _, _, _ in val_loader:
                score = module.score_sources(batch_x.float().to(self.device))
                batch_total = score.sum(dim=0)
                total = batch_total if total is None else total + batch_total
                count += score.shape[0]
            if count == 0:
                raise ValueError('Source selection requires nonempty validation data')
            sources = module.select_sources(total / count)
        self.model.train(previous)
        print('Validation-selected source indices:', sources.tolist())

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach()
                true = batch_y.detach()

                loss = criterion(pred, true)

                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        if getattr(self.args, 'measure_performance', False) and PerformanceRecorder is None:
            raise RuntimeError('Benchmark requires utils/perf_measurement.py')
        performance = PerformanceRecorder(self, setting) if PerformanceRecorder else None
        self._performance_recorder = performance
        train_data, train_loader = self._get_data(flag='train')

        # ====================== AUTO DATA-DRIVEN GRID ======================
        # Chỉ chạy khi model là MS_JDKAN_researching_2 (phiên bản mới)
        if hasattr(self.model, 'analyze_wavelet_stats') and hasattr(self.model, 'setup_data_driven_grids'):
            print("\n🔍 [MS_JDKAN_researching_2] Analyzing wavelet statistics from train data...")
            stats = self.model.analyze_wavelet_stats(train_loader, self.device)
            self.model.setup_data_driven_grids(stats)
            print("✅ [MS_JDKAN_researching_2] Data-driven grid + overlap đã được setup tự động!")
        # ===================================================================

        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        
        scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                            steps_per_epoch=train_steps,
                                            pct_start=self.args.pct_start,
                                            epochs=self.args.train_epochs,
                                            max_lr=self.args.learning_rate)

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            if performance is not None:
                performance.start_epoch()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader): # Duyệt qua từng batch
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        loss = self._training_loss(batch_x, batch_x_mark, dec_inp, batch_y_mark,
                                                   batch_y[:, -self.args.pred_len:, :], criterion)
                        train_loss.append(loss.item())
                else:
                    loss = self._training_loss(batch_x, batch_x_mark, dec_inp, batch_y_mark,
                                               batch_y[:, -self.args.pred_len:, :], criterion)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0 or (i == 1 and hasattr(self, '_last_source_losses')):
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    if hasattr(self, '_last_source_losses'):
                        print('Source losses:', self._last_source_losses)
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    if self.args.grad_clip > 0:
                        scaler.unscale_(model_optim)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    if self.args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                    model_optim.step()
                
                # Step scheduler after each batch for OneCycleLR
                if self.args.lradj == 'TST':
                    scheduler.step()

            if performance is not None:
                performance.end_epoch(epoch + 1)
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            self._calibrate_sources(vali_loader)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        performance = getattr(self, "_performance_recorder", None)
        if getattr(self.args, 'measure_performance', False) and PerformanceRecorder is None:
            raise RuntimeError('Benchmark requires utils/perf_measurement.py')
        if performance is None and PerformanceRecorder is not None:
            performance = PerformanceRecorder(self, setting)
        if performance is not None:
            performance.inference(test_data)

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # ================= THÊM BIẾN ĐO LƯỜNG =================
        import time
        inference_times = []
        if self.args.use_gpu:
            torch.cuda.reset_peak_memory_stats(self.device) # Reset bộ đếm memory
        # ======================================================

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                
                # --- BẮT ĐẦU ĐO THỜI GIAN ---
                batch_start_time = time.time()
                
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                
                # Dừng đồng bộ GPU nếu dùng CUDA để tính thời gian chính xác
                if self.args.use_gpu:
                    torch.cuda.synchronize(self.device)
                
                # --- KẾT THÚC ĐO THỜI GIAN ---
                inference_times.append(time.time() - batch_start_time)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        # ================= TỔNG HỢP KẾT QUẢ ĐO LƯỜNG =================
        total_inference_time = np.sum(inference_times)
        avg_batch_inference_time = np.mean(inference_times)
        peak_memory = 0.0
        if self.args.use_gpu:
            peak_memory = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2) # Tính bằng MB

        print(f"\n[PERFORMANCE] Total Inference Time: {total_inference_time:.4f} s")
        print(f"[PERFORMANCE] Avg Inference Time / Batch: {avg_batch_inference_time:.6f} s")
        print(f"[PERFORMANCE] Peak GPU Memory Allocated: {peak_memory:.2f} MB\n")
        # =============================================================

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        if save_evaluation is not None:
            save_evaluation(self.args, preds, trues)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw_val = np.array(dtw_list).mean()
        else:
            dtw_val = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw_val))
        
        # Lưu kết quả metric vào file text
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw_val) + '\n')
        # Lưu thêm Performance Metrics
        f.write(f'Total Time: {total_inference_time:.4f}s, Avg Batch Time: {avg_batch_inference_time:.6f}s, Peak Mem: {peak_memory:.2f}MB\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        return
