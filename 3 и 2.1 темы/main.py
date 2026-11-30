# Тема 2.1. Pandas — задания 7–12; Тема 3. Pandas — задания 1–6
# доп пакеты: python -m pip install pandas pyarrow tables
from pathlib import Path
import time
import pandas as pd

BASE = Path(__file__).resolve().parent

# ---------------- ТЕМА 3: ЗАДАНИЯ 1–6 ----------------
# 1. Создаём DataFrame с нужными полями
print('\n=== ЗАДАНИЕ 1: DataFrame ===')
df = pd.DataFrame({
    'id': [1, 2, 3, 4, 5], 'name': ['Иван', 'Мария', 'Пётр', 'Анна', 'Олег'],
    'age': [21, 22, 20, 23, 21], 'salary': [45000, 52000, 39000, 61000, 48000],
    'department': ['IT', 'HR', 'IT', 'Sales', 'HR'],
    'hiredate': pd.to_datetime(['2023-02-10', '2022-05-15', '2024-01-20', '2021-09-01', '2023-07-12']),
    'is_active': [True, True, False, True, True]
})
print(df)

# 2. Сохраняем CSV с индексом и без, читаем файл и сравниваем типы/размеры
print('\n=== ЗАДАНИЕ 2: CSV ===')
csv_index = BASE / 'data_with_index.csv'
csv_no_index = BASE / 'data_without_index.csv'
df.to_csv(csv_index)
df.to_csv(csv_no_index, index=False)
loaded_csv = pd.read_csv(csv_no_index, parse_dates=['hiredate'])
print(loaded_csv)
print('Типы после чтения CSV:\n', loaded_csv.dtypes)
print('CSV с индексом:', csv_index.stat().st_size, 'байт')
print('CSV без индекса:', csv_no_index.stat().st_size, 'байт')

# 3. Создаём DataFrame с вложенными данными, записываем JSON в разных ориентациях
print('\n=== ЗАДАНИЕ 3: JSON ===')
df_nested = pd.DataFrame({
    'id': [1, 2, 3], 'name': ['Иван', 'Мария', 'Пётр'],
    'skills': [['Python', 'SQL'], ['Excel', 'PowerPoint'], ['Python', 'C++']],
    'details': [{'city': 'Москва', 'level': 'junior'}, {'city': 'Казань', 'level': 'middle'}, {'city': 'Самара', 'level': 'junior'}]
})
for orient in ['records', 'columns', 'index', 'split']:
    path = BASE / f'data_{orient}.json'
    df_nested.to_json(path, orient=orient, force_ascii=False, indent=2)
    print(f'{orient}: {path.stat().st_size} байт')
json_loaded = pd.read_json(BASE / 'data_records.json')
normalized = pd.json_normalize(json_loaded.to_dict(orient='records'))
print('json_normalize:\n', normalized)

# 4. Parquet: пробуем разные сжатия, замеряем размер и скорость, читаем отдельные колонки
print('\n=== ЗАДАНИЕ 4: PARQUET ===')
parquet_stats = []
for compression in ['snappy', 'gzip', 'brotli']:
    path = BASE / f'data_{compression}.parquet'
    try:
        t0 = time.perf_counter()
        df.to_parquet(path, compression=compression, index=False)
        write_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        read_df = pd.read_parquet(path)
        read_time = time.perf_counter() - t0
        selected = pd.read_parquet(path, columns=['name', 'salary'])  # column pruning
        print(f'{compression}: выборочные столбцы:\n{selected}')
        print('Типы:', read_df.dtypes.to_dict())
        parquet_stats.append({'format': f'Parquet {compression}', 'size_bytes': path.stat().st_size,
                             'write_sec': write_time, 'read_sec': read_time})
    except (ImportError, ValueError, OSError) as exc:
        print(f'Parquet {compression} пропущен: {exc}')

# 5. HDF5: сохраняем несколько DataFrame, используем fixed и table, выполняем where-запрос
print('\n=== ЗАДАНИЕ 5: HDF5 ===')
hdf_path = BASE / 'data_store.h5'
agg_df = df.groupby('department', as_index=False).agg(avg_salary=('salary', 'mean'), count=('id', 'count'))
try:
    with pd.HDFStore(hdf_path, mode='w') as store:
        store.put('employees_fixed', df, format='fixed', track_times=False)
        store.put('employees_table', df, format='table', data_columns=['salary', 'department'], track_times=False)
        store.put('department_stats', agg_df, format='fixed', track_times=False)
    print('Чтение одного ключа:\n', pd.read_hdf(hdf_path, key='employees_fixed'))
    print('where salary >= 45000:\n', pd.read_hdf(hdf_path, key='employees_table', where='salary >= 45000'))
    print('HDF5 размер:', hdf_path.stat().st_size, 'байт')
except (ImportError, ValueError, OSError) as exc:
    print('Для HDF5 нужен пакет tables (PyTables):', exc)

# 6. Итоговое сравнение размера и времени записи/чтения форматов
print('\n=== ЗАДАНИЕ 6: СРАВНЕНИЕ ФОРМАТОВ ===')
metrics = []
for path, label, with_index in [(csv_no_index, 'CSV без индекса', False), (csv_index, 'CSV с индексом', True)]:
    t0 = time.perf_counter(); df.to_csv(path, index=with_index); write_time = time.perf_counter() - t0
    t0 = time.perf_counter(); pd.read_csv(path); read_time = time.perf_counter() - t0
    metrics.append({'format': label, 'size_bytes': path.stat().st_size, 'write_sec': write_time, 'read_sec': read_time})
metrics.extend(parquet_stats)
try:
    t0 = time.perf_counter(); df.to_hdf(hdf_path, key='metric_table', mode='a', format='table'); write_time = time.perf_counter() - t0
    t0 = time.perf_counter(); pd.read_hdf(hdf_path, key='metric_table'); read_time = time.perf_counter() - t0
    metrics.append({'format': 'HDF5 table', 'size_bytes': hdf_path.stat().st_size, 'write_sec': write_time, 'read_sec': read_time})
except (ImportError, ValueError, OSError):
    pass
comparison = pd.DataFrame(metrics)
print(comparison.to_string(index=False))
comparison.to_csv(BASE / 'format_comparison.csv', index=False)
print('Вывод: CSV удобен для обмена, Parquet подходит для аналитики и выборочного чтения колонок, HDF5 — для нескольких таблиц и запросов.')

# ---------------- ТЕМА 2.1: ЗАДАНИЯ 7–12 ----------------

orders_path = BASE / 'orders.csv'
# 7. Чистим поля и рассчитываем выручку
print('\n=== ЗАДАНИЕ 7: ПОДГОТОВКА df1 ===')
df1 = pd.read_csv(orders_path)
df1['client_clean'] = df1['client'].astype(str).str.strip().str.title()
df1['city_clean'] = df1['city'].astype(str).str.strip().str.title()
df1['category_clean'] = df1['category'].astype(str).str.replace(r'\s+', '', regex=True).str.lower()
df1['product_clean'] = df1['product'].astype(str).str.replace(r'\s+', '', regex=True).str.upper()
df1['revenue'] = (pd.to_numeric(df1['qty']) * pd.to_numeric(df1['price']) * (1 - pd.to_numeric(df1['discount']))).round(2)
print(df1[['client_clean', 'city_clean', 'category_clean', 'product_clean', 'revenue']].head())

# 8. Dense rank по убыванию выручки; сортировка revenue desc, order_date asc
print('\n=== ЗАДАНИЕ 8: df2 ===')
df2 = df1.copy()
df2['revenue_rank'] = df2['revenue'].rank(method='dense', ascending=False).astype(int)
df2 = df2.sort_values(['revenue', 'order_date'], ascending=[False, True])
print(df2[['order_id', 'revenue', 'revenue_rank', 'order_date']])

# 9. Даты и дополнительные календарные поля
print('\n=== ЗАДАНИЕ 9: df3 ===')
df3 = df2.copy()
df3['order_date'] = pd.to_datetime(df3['order_date'])
df3['order_year'] = df3['order_date'].dt.year
df3['order_month'] = df3['order_date'].dt.month
df3['order_quarter'] = df3['order_date'].dt.quarter
df3['order_weekday'] = df3['order_date'].dt.day_name()
df3['is_weekend'] = df3['order_date'].dt.day_of_week >= 5
df3['delivery_date'] = df3['order_date'] + pd.to_timedelta(pd.to_numeric(df3['delivery_days']), unit='D')
month_end = df3['order_date'] + pd.offsets.MonthEnd(0)
df3['days_to_month_end'] = (month_end - df3['order_date']).dt.days
print(df3[['order_date', 'order_year', 'order_month', 'order_quarter', 'order_weekday', 'is_weekend', 'delivery_date', 'days_to_month_end']])

# 10. Флаг дубликатов, оставляем комбинацию с максимальной выручкой, сортируем по order_id
print('\n=== ЗАДАНИЕ 10: df4 ===')
df4 = df3.copy()
keys = ['client_clean', 'order_date', 'product_clean']
df4['duplicate_group_flag'] = df4.duplicated(keys, keep=False)
df4 = df4.sort_values('revenue', ascending=False).drop_duplicates(keys, keep='first')
df4 = df4.sort_values('order_id')
print(df4[['order_id', *keys, 'duplicate_group_flag', 'revenue']])

# 11. Категории выручки, русские статусы и признак использования промокода
print('\n=== ЗАДАНИЕ 11: df5 ===')
df5 = df4.copy()
df5['revenue_segment'] = pd.cut(df5['revenue'], bins=[0, 1000, 5000, 20000, float('inf')],
                                labels=['low', 'medium', 'high', 'vip'], right=False)
status_map = {'new': 'новый', 'paid': 'оплачен', 'shipped': 'отправлен', 'cancelled': 'отменён', 'returned': 'возврат'}
df5['status_ru'] = df5['status'].map(status_map)
df5['promo_used'] = df5['promo_code'] != 'NO_PROMO'
print(df5[['order_id', 'revenue', 'revenue_segment', 'status_ru', 'promo_used']])

# 12. Приоритет, email менеджера, комментарий и сохранение финального CSV
print('\n=== ЗАДАНИЕ 12: df6 / orders_final.csv ===')
df6 = df5.copy()
def get_priority(row):
    if row['status'] in ['cancelled', 'returned']:
        return 'archive'
    if row['revenue'] >= 20000 and row['delivery_days'] <= 3:
        return 'A'
    if row['revenue'] >= 5000:
        return 'B'
    return 'C'
df6['priority'] = df6.apply(get_priority, axis=1)
df6['manager_email'] = df6['manager'].astype(str).str.strip().str.lower().str.replace(r'\s+', '.', regex=True) + '@shop.ru'
df6['final_comment'] = df6['client_clean'] + ': ' + df6['priority'] + ', ' + df6['revenue_segment'].astype(str)
final_path = BASE / 'orders_final.csv'
df6.to_csv(final_path, index=False)
print(df6[['order_id', 'priority', 'manager_email', 'final_comment']])
print('Сохранено:', final_path)
print('\nВсе 12 заданий выполнены.')
