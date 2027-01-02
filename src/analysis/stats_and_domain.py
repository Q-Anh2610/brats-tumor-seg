"""Wilcoxon, PCA/t-SNE và domain shift từ CSV đã có, không train mô hình."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import PermutationMethod, rankdata, wilcoxon
import sklearn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


TEST_PATHS = {
    'U-Net++ 2D': 'results/unetpp_2d/eval_run02/per_case.csv',
    'SegFormer-B0': 'results/segformer_b0/run02_min_delta_001/eval_test/per_case.csv',
    'TransUNet': 'results/transunet/run02_seed42/eval_test/per_case.csv',
}
AFRICA_PATHS = {
    'SegFormer-B0': 'results/africa_external_eval/segformer_b0/run02_min_delta_001/per_case.csv',
    'TransUNet': 'results/africa_external_eval/transunet/run02_seed42/per_case.csv',
}
METRICS = ['dice', 'iou', 'hd95_mm']
COHORTS = ['All_146', '95_Glioma', '51_OtherNeoplasms']
EDA_FEATURES = ['wt_volume_ml', 'wt_ratio_in_brain'] + [
    f'{channel}_{stat}_brain'
    for channel in ['t1', 't1ce', 't2', 'flair'] for stat in ['mean', 'std']
]


def holm(pvalues):
    """Hiệu chỉnh Holm, giữ NaN cho phép kiểm định không thực hiện được."""
    values = np.asarray(pvalues, dtype=float)
    if np.any(np.isfinite(values) & ((values < 0) | (values > 1))):
        raise ValueError('p-value phải nằm trong [0, 1]')
    safe = np.where(np.isfinite(values), values, 1.0)
    order = np.argsort(safe, kind='stable')
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(safe[order] * np.arange(len(values), 0, -1)))
    adjusted[~np.isfinite(values)] = np.nan
    return adjusted


def load_scores(path, expected):
    """Ghép theo case_id, từ chối ID trùng, thiếu hoặc thừa."""
    frame = pd.read_csv(path)
    if not {'case_id', *METRICS}.issubset(frame.columns):
        raise ValueError(f'Thiếu cột metric: {path}')
    if frame['case_id'].isna().any() or not frame['case_id'].is_unique:
        raise ValueError(f'ID trống hoặc trùng: {path}')
    if set(frame['case_id']) != set(expected) or len(frame) != len(expected):
        raise ValueError(f'Danh sách bệnh nhân không khớp: {path}')
    for metric in METRICS:
        values = pd.to_numeric(frame[metric], errors='raise').to_numpy(float)
        if np.isnan(values).any() or (values < 0).any():
            raise ValueError(f'Metric không hợp lệ: {metric}')
        if metric != 'hd95_mm' and ((values > 1).any() or not np.isfinite(values).all()):
            raise ValueError(f'Metric không hữu hạn hoặc ngoài [0,1]: {metric}')
    return frame.set_index('case_id').loc[list(expected)]


def signed_test(a, b, metric, seed=42, resamples=99999):
    """Wilcoxon ghép cặp hai phía, HD95 chỉ kiểm định các cặp cùng hữu hạn."""
    if not a.index.equals(b.index):
        raise ValueError('Cần ghép đúng thứ tự bệnh nhân trước khi kiểm định')
    x, y = a[metric].to_numpy(float), b[metric].to_numpy(float)
    finite = np.isfinite(x) & np.isfinite(y)
    raw = x[finite] - y[finite]
    # Quy ước dấu: dương là mô hình A tốt hơn, HD95 nhỏ hơn tốt hơn.
    difference = np.round(-raw if metric == 'hd95_mm' else raw, 12)
    n = len(difference)
    zeros = int(np.count_nonzero(difference == 0))
    result = {
        'metric': metric, 'n_total': len(x), 'n_pairs_used': n,
        'n_nonfinite_pairs_excluded': int((~finite).sum()),
        'excluded_case_ids': json.dumps(a.index[~finite].tolist()),
        'n_zero_differences': zeros, 'wins_a': int((difference > 0).sum()),
        'wins_b': int((difference < 0).sum()),
        'mean_a_used': float(x[finite].mean()) if n else np.nan,
        'mean_b_used': float(y[finite].mean()) if n else np.nan,
        'mean_a_minus_b_used': float(raw.mean()) if n else np.nan,
        'median_difference_favoring_a': float(np.median(difference)) if n else np.nan,
        'test_scope': 'paired_finite_only' if (~finite).any() else 'all_paired_cases',
    }
    if not n:
        return dict(result, statistic=np.nan, p_raw=np.nan, rank_biserial_favoring_a=np.nan, status='no_finite_pairs')
    ranks = rankdata(np.abs(difference), method='average')
    positive, negative = ranks[difference > 0].sum(), ranks[difference < 0].sum()
    effect = (positive - negative) / (positive + negative) if positive + negative else 0.0
    if zeros == n:
        return dict(result, statistic=0.0, p_raw=1.0, rank_biserial_favoring_a=0.0, status='all_differences_zero')
    method = PermutationMethod(n_resamples=resamples, batch=512, rng=np.random.default_rng(seed))
    test = wilcoxon(difference, zero_method='pratt', alternative='two-sided', method=method)
    return dict(result, statistic=float(test.statistic), p_raw=float(test.pvalue),
                rank_biserial_favoring_a=float(effect), status='ok')


def adjust_table(rows, family):
    table = pd.DataFrame(rows)
    table['p_holm'] = holm(table['p_raw'])
    table['reject_holm_005'] = table['p_holm'] < 0.05
    table['holm_family'] = family
    table['holm_family_size'] = len(table)
    return table


def source_pca(source, target):
    """Fit scaler và PCA chỉ trên source, dùng cùng phép biến đổi cho Africa."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Đặc trưng encoder có NaN/inf')
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1] or len(source) < 3:
        raise ValueError('Ma trận đặc trưng không phù hợp')
    scaler = StandardScaler().fit(source)
    pca = PCA(n_components=2, svd_solver='full').fit(scaler.transform(source))
    coordinates = pca.transform(scaler.transform(np.vstack([source, target])))
    return coordinates, scaler, pca


def correlation_permutations(x, y, seed=42, resamples=99999):
    """Spearman rho và p hoán vị hai phía, không dùng xấp xỉ p cho mẫu nhỏ."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Dữ liệu tương quan thiếu hoặc không hữu hạn')
    ranked_x = np.column_stack([rankdata(x[:, k]) for k in range(x.shape[1])])
    ranked_y = rankdata(y)
    ranked_x -= ranked_x.mean(axis=0)
    ranked_y -= ranked_y.mean()
    denominator = np.linalg.norm(ranked_x, axis=0) * np.linalg.norm(ranked_y)
    valid = denominator > 0
    rho = np.full(x.shape[1], np.nan)
    p = np.full(x.shape[1], np.nan)
    if not valid.any():
        return rho, p
    rho[valid] = (ranked_y @ ranked_x[:, valid]) / denominator[valid]
    counts = np.zeros(valid.sum(), dtype=int)
    rng = np.random.default_rng(seed)
    remaining = resamples
    while remaining:
        batch = min(512, remaining)
        permuted_y = rng.permuted(np.broadcast_to(ranked_y, (batch, len(y))), axis=1)
        permuted_rho = permuted_y @ ranked_x[:, valid] / denominator[valid]
        counts += (np.abs(permuted_rho) >= np.abs(rho[valid]) - 1e-12).sum(axis=0)
        remaining -= batch
    p[valid] = (counts + 1) / (resamples + 1)
    return rho, p


class Inputs:
    """Ghi nguồn và hash, gồm hash chuẩn hóa xuống dòng để đối chiếu Windows/Colab."""
    def __init__(self, root):
        self.root, self.files = root, {}

    def path(self, relative):
        path = self.root / relative
        raw = path.read_bytes()
        self.files[relative] = {
            'sha256_raw': hashlib.sha256(raw).hexdigest(),
            'sha256_lf': hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest(),
        }
        return path

    def json(self, relative):
        return json.loads(self.path(relative).read_text(encoding='utf-8'))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def embedding_plot(scores, columns, destination, title, labels):
    figure, axis = plt.subplots(figsize=(8, 6))
    for cohort, color, marker in [('BraTS2020_test55', '#2864b7', 'o'), ('95_Glioma', '#dd7624', '^'), ('51_OtherNeoplasms', '#199473', 's')]:
        subset = scores[scores['cohort'] == cohort]
        axis.scatter(subset[columns[0]], subset[columns[1]], s=35, alpha=0.75,
                     label=f'{cohort} (n={len(subset)})', c=color, marker=marker, edgecolors='none')
    axis.set(xlabel=labels[0], ylabel=labels[1], title=title)
    axis.legend(fontsize=8)
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def metric_boxplot(models, destination, title):
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.7))
    for axis, metric in zip(axes, METRICS):
        arrays = [frame[metric].to_numpy(float) for frame in models.values()]
        finite = [a[np.isfinite(a)] for a in arrays]
        axis.boxplot(finite, widths=0.5, showfliers=True)
        axis.set_xticks(np.arange(1, len(models) + 1))
        axis.set_xticklabels(list(models), rotation=16, ha='right', fontsize=8)
        axis.set_title(metric + (' (finite cases only)' if any(len(x) != len(y) for x, y in zip(finite, arrays)) else ''))
        axis.grid(axis='y', alpha=0.2)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def analysis(root, output, seed=42, resamples=99999, do_tsne=False):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Thư mục phân tích đã có file, chọn thư mục mới')
    if resamples < 999:
        raise ValueError('Dùng ít nhất 999 hoán vị, mặc định 99999')
    output.mkdir(parents=True, exist_ok=True)
    figures = output / 'figures'
    figures.mkdir()
    inputs = Inputs(root)
    test_ids = inputs.json('configs/splits.json')['splits']['test']
    if len(test_ids) != 55 or len(set(test_ids)) != 55:
        raise ValueError('Cần đúng 55 bệnh nhân test')
    test = {label: load_scores(inputs.path(path), test_ids) for label, path in TEST_PATHS.items()}
    test_manifests = [inputs.json(str(Path(p).parent / 'run_manifest.json').replace('\\', '/')) for p in TEST_PATHS.values()]
    truth_hashes = [{r['case_id']: r['gt_sha256'] for r in m['inputs']} for m in test_manifests]
    if not all(h == truth_hashes[0] for h in truth_hashes):
        raise ValueError('Các mô hình không dùng cùng GT test')
    print('Đã kiểm tra test 55 ca, ghép đúng ID và hash GT', flush=True)

    rows = []
    for a, b in combinations(test, 2):
        for metric in METRICS:
            rows.append(dict(model_a=a, model_b=b, **signed_test(test[a], test[b], metric, seed, resamples)))
    test_stats = adjust_table(rows, 'test55_three_architectures_9_tests')
    test_stats.to_csv(output / 'wilcoxon_test55.csv', index=False)

    dice_only = load_scores(inputs.path('results/transunet/dice_only_seed42/eval_test/per_case.csv'), test_ids)
    loss_stats = adjust_table([
        dict(model_a='TransUNet Dice+BCE', model_b='TransUNet Dice only', **signed_test(test['TransUNet'], dice_only, metric, seed, resamples))
        for metric in METRICS
    ], 'test55_loss_3_tests')
    loss_stats.to_csv(output / 'wilcoxon_loss.csv', index=False)

    africa_ids = inputs.json('results/africa_external_eval/segformer_b0/run02_min_delta_001/inference_case_list.json')['splits']['test']
    if len(africa_ids) != 146 or len(set(africa_ids)) != 146:
        raise ValueError('Cần đúng 146 ca Africa')
    africa = {label: load_scores(inputs.path(path), africa_ids) for label, path in AFRICA_PATHS.items()}
    groups = africa['SegFormer-B0']['group']
    if groups.value_counts().to_dict() != {'95_Glioma': 95, '51_OtherNeoplasms': 51}:
        raise ValueError('Phân nhóm Africa không đúng 95/51')
    if not groups.equals(africa['TransUNet']['group']):
        raise ValueError('Hai mô hình không khớp nhóm Africa')
    africa_manifests = [inputs.json(str(Path(p).parent / 'eval_manifest.json').replace('\\', '/')) for p in AFRICA_PATHS.values()]
    if any(m['gt_source'] != 'restored_nearest_from_brats_africa_preprocessed_224_v11_npz' for m in africa_manifests):
        raise ValueError('Phương pháp GT Africa khác nhau')

    def africa_tests(a, b):
        records = []
        for cohort in COHORTS:
            ids = africa_ids if cohort == 'All_146' else groups.index[groups == cohort].tolist()
            for metric in METRICS:
                records.append(dict(model_a=a[0], model_b=b[0], cohort=cohort,
                                    **signed_test(a[1].loc[ids], b[1].loc[ids], metric, seed, resamples)))
        return records

    africa_stats = adjust_table(africa_tests(('SegFormer-B0', africa['SegFormer-B0']), ('TransUNet', africa['TransUNet'])), 'africa_member_b_9_tests')
    africa_stats.to_csv(output / 'wilcoxon_africa_member_b.csv', index=False)

    # U-Net++ Africa chỉ có bản +LCC, luôn tách khỏi so sánh kiến trúc thuần.
    lcc_path = 'results/africa_external_eval/unetpp/unetpp_2d_eval_lcc/per_case.csv'
    lcc = load_scores(inputs.path(lcc_path), africa_ids)
    lcc_manifest = inputs.json('results/africa_external_eval/unetpp/unetpp_2d_eval_lcc/eval_manifest.json')
    if not groups.equals(lcc['group']) or 'LCC' not in lcc_manifest['model_label'] or lcc_manifest['gt_source'] != africa_manifests[0]['gt_source']:
        raise ValueError('Cần bản U-Net++ 2D +LCC đúng cohort và GT')
    lcc_rows = []
    for label, frame in africa.items():
        lcc_rows.extend(africa_tests(('U-Net++ 2D +LCC', lcc), (label, frame)))
    lcc_stats = adjust_table(lcc_rows, 'africa_lcc_exploratory_18_tests')
    lcc_stats['scope_note'] = 'Pipeline comparison, U-Net++ has LCC postprocessing, not pure architecture effect'
    lcc_stats.to_csv(output / 'wilcoxon_africa_lcc_exploratory.csv', index=False)
    print('Đã xong Wilcoxon, hiệu chỉnh Holm và ghi số cặp HD95 bị loại', flush=True)

    feature_paths = ['results/transunet/run02_seed42/encoder_features_test.csv',
                     'results/africa_external_eval/transunet/run02_seed42/encoder_features_africa.csv']
    source_features, target_features = [pd.read_csv(inputs.path(p)) for p in feature_paths]
    for frame, expected in [(source_features, test_ids), (target_features, africa_ids)]:
        if not frame['case_id'].is_unique or set(frame['case_id']) != set(expected):
            raise ValueError('Đặc trưng không đủ hoặc trùng ID')
    source_features = source_features.set_index('case_id').loc[test_ids]
    target_features = target_features.set_index('case_id').loc[africa_ids]
    feature_columns = [f'f{k:03d}' for k in range(768)]
    if any(not set(feature_columns).issubset(f.columns) for f in [source_features, target_features]):
        raise ValueError('Cần đủ 768 chiều encoder TransUNet')
    source_log = inputs.json('results/transunet/run02_seed42/inference_cost.json')
    target_log = inputs.json('results/africa_external_eval/transunet/run02_seed42/inference_cost_africa.json')
    if source_log['checkpoint'] != target_log['checkpoint'] or source_log['feature_scope'] != target_log['feature_scope']:
        raise ValueError('Đặc trưng không dùng cùng checkpoint/cách pooling')
    source_x = source_features[feature_columns].to_numpy(float)
    target_x = target_features[feature_columns].to_numpy(float)
    coordinates, scaler, pca = source_pca(source_x, target_x)
    scores = pd.DataFrame({
        'case_id': test_ids + africa_ids,
        'cohort': ['BraTS2020_test55'] * 55 + groups.loc[africa_ids].tolist(),
        'pc1': coordinates[:, 0], 'pc2': coordinates[:, 1],
        'transunet_dice': np.r_[test['TransUNet']['dice'].to_numpy(), africa['TransUNet']['dice'].to_numpy()],
    })
    scores.to_csv(output / 'encoder_pca_scores.csv', index=False)
    pd.DataFrame({'feature': feature_columns, 'scaler_mean': scaler.mean_, 'scaler_scale': scaler.scale_,
                  'pca_center': pca.mean_, 'pc1_loading': pca.components_[0], 'pc2_loading': pca.components_[1]}).to_csv(output / 'encoder_pca_transform.csv', index=False)
    save_json(output / 'encoder_pca_metadata.json', {
        'checkpoint': source_log['checkpoint'], 'n_source': 55, 'n_africa': 146, 'n_features': 768,
        'fit_scope': 'StandardScaler and PCA fit on the 55 source test vectors only, exploratory visualization, no source train vectors available',
        'source_fit_case_ids': test_ids, 'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
        'whiten': False, 'solver': 'full', 'feature_scope': source_log['feature_scope'],
    })
    embedding_plot(scores, ['pc1', 'pc2'], figures / 'encoder_pca.png', 'TransUNet encoder: source-fitted PCA',
                   [f'PC1 ({pca.explained_variance_ratio_[0]:.1%} source variance)', f'PC2 ({pca.explained_variance_ratio_[1]:.1%} source variance)'])
    if do_tsne:
        all_scaled = scaler.transform(np.vstack([source_x, target_x]))
        reducer = PCA(n_components=min(50, len(source_x) - 1), svd_solver='full').fit(scaler.transform(source_x))
        low_dim = reducer.transform(all_scaled)
        embedding = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto', max_iter=1000, random_state=seed, n_jobs=1).fit_transform(low_dim)
        tsne_scores = scores[['case_id', 'cohort']].copy()
        tsne_scores['tsne1'], tsne_scores['tsne2'] = embedding[:, 0], embedding[:, 1]
        tsne_scores.to_csv(output / 'encoder_tsne_scores.csv', index=False)
        save_json(output / 'encoder_tsne_metadata.json', {'fit_scope': 'Joint 201-case exploratory visualization, no out-of-sample inference claim',
                  'pre_pca_fit_scope': 'source test 55 only', 'pre_pca_components': reducer.n_components_, 'perplexity': 30,
                  'max_iter': 1000, 'seed': seed, 'init': 'pca', 'learning_rate': 'auto'})
        embedding_plot(tsne_scores, ['tsne1', 'tsne2'], figures / 'encoder_tsne.png', 'TransUNet encoder: joint exploratory t-SNE', ['t-SNE 1', 't-SNE 2'])
    print('Đã xong PCA' + (' và t-SNE' if do_tsne else ''), flush=True)

    eda = pd.read_csv(inputs.path('results/africa/africa_compare_run01/inputs/eda_africa_cases.csv'))
    if not eda['case_id'].is_unique or set(eda['case_id']) != set(africa_ids):
        raise ValueError('EDA Africa không khớp 146 ID')
    eda = eda.set_index('case_id').loc[africa_ids]
    if not eda['group'].equals(groups):
        raise ValueError('Nhóm EDA và nhóm đánh giá không khớp')
    correlations, joined = [], []
    for model_index, (label, frame) in enumerate(africa.items()):
        current = eda[EDA_FEATURES + ['group']].join(frame[['dice', 'iou', 'hd95_mm']])
        current['model'] = label
        joined.append(current.reset_index())
        for cohort_index, cohort in enumerate(COHORTS):
            subset = current if cohort == 'All_146' else current[current['group'] == cohort]
            rho, p = correlation_permutations(subset[EDA_FEATURES].to_numpy(float), subset['dice'].to_numpy(float),
                                               seed + 10 * model_index + cohort_index, resamples)
            for feature, correlation, pvalue in zip(EDA_FEATURES, rho, p):
                correlations.append({'model': label, 'cohort': cohort, 'feature': feature, 'n_cases': len(subset),
                                     'spearman_rho': correlation, 'p_raw': pvalue,
                                     'feature_scope': 'Raw MRI intensity before preprocessing z-score, exploratory association',
                                     'status': 'ok' if np.isfinite(correlation) else 'constant_rank_or_outcome'})
    correlations = adjust_table(correlations, 'africa_feature_dice_exploratory_60_tests')
    correlations.to_csv(output / 'africa_feature_correlations.csv', index=False)
    joined = pd.concat(joined, ignore_index=True)
    joined.to_csv(output / 'africa_features_and_scores.csv', index=False)
    for feature, x_label, filename in [
        ('wt_volume_ml', 'log10(1 + WT volume in mL)', 'africa_volume_vs_dice.png'),
        ('flair_mean_brain', 'Raw FLAIR brain mean, before z-score', 'africa_flair_vs_dice.png'),
    ]:
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for axis, label in zip(axes, africa):
            for group, color in [('95_Glioma', '#dd7624'), ('51_OtherNeoplasms', '#199473')]:
                subset = joined[(joined['model'] == label) & (joined['group'] == group)]
                values = subset[feature].to_numpy(float)
                if feature == 'wt_volume_ml':
                    values = np.log10(1 + values)
                axis.scatter(values, subset['dice'], s=24, alpha=0.7, label=group, color=color)
            axis.set(xlabel=x_label, ylabel='Dice, per case', title=label, ylim=(-0.03, 1.03))
            axis.legend(fontsize=8)
            axis.grid(alpha=0.2)
        figure.tight_layout()
        figure.savefig(figures / filename, dpi=180)
        plt.close(figure)
    metric_boxplot(test, figures / 'test55_metrics.png', 'BraTS 2020: same 55 test patients')
    metric_boxplot(africa, figures / 'africa_metrics.png', 'Africa: same 146 patients, finite HD95 shown separately')

    notes = '''# Phân tích cuối kỳ, thành viên B

## Wilcoxon và cách đọc

Các bảng ghép theo case_id, từ chối ID thiếu, thừa hoặc trùng. Wilcoxon hai phía dùng
zero_method=pratt và hoán vị với seed cố định, mặc định 99999 lần. Đây là p-value
Monte Carlo, không gọi là p exact nếu không liệt kê đủ toàn bộ hoán vị. Sai khác được làm
tròn 12 chữ số trước khi xếp hạng để tránh chênh lệch dấu phẩy động tạo hạng giả.

Đọc p_holm và reject_holm_005, không chọn riêng p_raw nhỏ nhất. Các family Holm là
9 kiểm định kiến trúc test55, 3 kiểm định loss, 9 kiểm định Africa của hai mô hình B
và 18 kiểm định bổ sung với U-Net++ +LCC. Mỗi family được ghi trong CSV và không gộp
kết quả hậu xử lý LCC thành hiệu ứng kiến trúc thuần.

Dice/IoU giữ cả ca dự đoán rỗng. HD95 không hữu hạn không bị đổi thành 0, chỉ loại
cặp đó khỏi kiểm định HD95 và ghi n_pairs_used, n_nonfinite_pairs_excluded cùng ID.
Kết luận HD95 từ bảng là có điều kiện trên các cặp hữu hạn, không đại diện cho lỗi
rỗng bị loại. Giá trị rank_biserial_favoring_a dương có nghĩa A tốt hơn theo hướng metric.

Wilcoxon kiểm tra phân bố sai khác ghép cặp, với giả định đối xứng phù hợp để diễn
giải như kiểm định vị trí. Không tự chứng minh ưu thế lâm sàng hoặc kiến trúc là
nguyên nhân chênh lệch. Tất cả mô hình chính chỉ có một seed train.

## Đặc trưng encoder và domain shift

PCA dùng 768 chiều từ cùng checkpoint TransUNet, pooling theo các lát có não và
không dùng mask u để chọn lát. Scaler và PCA chỉ fit trên 55 vector test BraTS 2020,
vì chưa có vector của 259 ca train. Đây là phân tích mô tả hậu kiểm, không dùng để
chọn checkpoint, thay split hoặc chỉnh siêu tham số mô hình.

Nếu bật t-SNE, bước PCA 50 chiều trước đó fit trên source55. t-SNE fit chung 201 ca
để trực quan hóa với perplexity 30 và seed cố định, không có tuyên bố dự đoán ngoài
mẫu. Khoảng cách và cụm trong hình không đủ để chứng minh nguyên nhân domain shift.

Tương quan Spearman giữa Dice và 10 đặc trưng EDA được tính cho hai mô hình B ở ba
nhóm, tổng 60 phép kiểm định và hiệu chỉnh Holm chung. p được lấy bằng hoán vị hai
phía theo |rho| với hiệu chỉnh cộng 1, không dùng xấp xỉ mẫu lớn cho các nhóm 51/95/146.
Đặc trưng cường độ là raw MRI trước z-score, nên chỉ diễn giải như liên hệ thăm dò,
không gọi đó là cường độ thực tế mà model đã nhận sau chuẩn hóa.

GT Africa được khôi phục nearest từ NPZ 224, chưa đối chiếu GT NIfTI gốc. BraTS 2020
và Africa là hai quần thể khác nhau, chênh lệch Dice trung bình không phải giảm
ghép cặp theo cùng bệnh nhân. Các nhóm All/95/51 chồng lấn nhau và không phải ba
thí nghiệm độc lập, đã đưa chung vào family điều chỉnh tương ứng.

## Tài liệu phương pháp

- SciPy wilcoxon, Parameters và Notes: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html
- SciPy PermutationMethod, Parameters: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.PermutationMethod.html
- SciPy spearmanr, mô tả p-value và Examples: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
- statsmodels multipletests, method holm: https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html
- scikit-learn PCA, Parameters và Attributes: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
- scikit-learn TSNE, Parameters và Notes: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html

Các trang này không đánh số trang. Khi viết báo cáo, ghi tên mục thay vì tự đặt số
trang. Các lựa chọn family, seed, số hoán vị và phạm vi PCA là thiết lập phân tích
của nhóm, không phải thông số do các tài liệu trên bắt buộc.
'''
    (output / 'README_RESULTS.md').write_text(notes, encoding='utf-8')
    save_json(output / 'analysis_manifest.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
                     'scikit-learn': sklearn.__version__, 'matplotlib': matplotlib.__version__},
        'script_sha256_lf': hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
        'seed': seed, 'resamples': resamples, 'tsne': do_tsne, 'inputs': inputs.files,
        'wilcoxon': {'alternative': 'two-sided', 'zero_method': 'pratt', 'difference_round_decimals': 12,
                     'method': 'PermutationMethod', 'hd95_policy': 'paired finite only with excluded IDs reported'},
        'n_test': 55, 'n_africa': 146, 'pca_fit_n_source_test': 55, 'encoder': 'TransUNet 768D, same checkpoint',
    })
    print('Hoàn thành phân tích:', output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path('.'))
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resamples', type=int, default=99999)
    parser.add_argument('--tsne', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        analysis(args.repo_root.resolve(), args.out_dir.resolve(), args.seed, args.resamples, args.tsne)


if __name__ == '__main__':
    main()
