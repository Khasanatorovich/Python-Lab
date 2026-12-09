# python -m pip install pandas sqlalchemy openpyxl duckdb pyarrow
import sqlite3
import time
import shutil
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

BASE_DIR = Path(__file__).resolve().parent
STUDENTS_DB = BASE_DIR / "Students.db"


def task1():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 1. SQLite: школы и учителя")
    db_path = BASE_DIR / "test.db"

    if db_path.exists():
        db_path.unlink()

    con = sqlite3.connect(db_path)
    cur = con.cursor()

    cur.executescript("""
    CREATE TABLE School (
        School_Id INTEGER NOT NULL PRIMARY KEY,
        School_Name TEXT NOT NULL,
        Place_Count INTEGER NOT NULL
    );

    CREATE TABLE Teacher (
        Teacher_Id INTEGER NOT NULL PRIMARY KEY,
        Teacher_Name TEXT NOT NULL,
        School_Id INTEGER NOT NULL,
        Joining_Date TEXT NOT NULL,
        Speciality TEXT NOT NULL,
        Salary INTEGER NOT NULL,
        Experience INTEGER
    );

    INSERT INTO School VALUES
    (1, 'Протон', 200),
    (2, 'Преспектива', 300),
    (3, 'Спектр', 400),
    (4, 'Содружество', 500);

    INSERT INTO Teacher VALUES
    (101, 'Галина', 1, '2021-2-10', 'Физик', 40000, NULL),
    (102, 'Мария', 1, '2018-07-23', 'Химик', 20000, NULL),
    (103, 'Ольга', 2, '2022-05-19', 'Информатик', 25000, NULL),
    (104, 'Полина', 2, '2017-12-28', 'Физик', 28000, NULL),
    (105, 'Лидия', 3, '2015-06-04', 'Информатик', 42000, NULL),
    (106, 'Анастасия', 3, '2019-09-11', 'Трудовик', 30000, NULL),
    (107, 'Ирина', 4, '2020-08-21', 'Информатик', 32000, NULL),
    (108, 'Виктория', 4, '2017-10-17', 'Географ', 30000, NULL);
    """)

    version = cur.execute("SELECT sqlite_version()").fetchone()[0]
    print("Версия SQLite:", version)

    cur.execute("""
        UPDATE Teacher
        SET Experience = CAST(strftime('%Y', 'now') AS INTEGER)
                        - CAST(substr(Joining_Date, 1, 4) AS INTEGER)
    """)
    con.commit()

    print("\nДанные по школам и учителям:")
    rows = cur.execute("""
        SELECT School.School_Id, School.School_Name, School.Place_Count,
               Teacher.Teacher_Id, Teacher.Teacher_Name, Teacher.School_Id,
               Teacher.Joining_Date, Teacher.Speciality, Teacher.Salary,
               Teacher.Experience
        FROM School
        JOIN Teacher ON School.School_Id = Teacher.School_Id
        ORDER BY School.School_Id, Teacher.Teacher_Id
    """).fetchall()

    for row in rows:
        (school_id, school_name, places, teacher_id, teacher_name,
         teacher_school_id, joining_date, speciality, salary, experience) = row
        print(f"\nID школы: {school_id}")
        print(f"Название школы: {school_name}")
        print(f"Количество мест: {places}")
        print("Данные по учителю:")
        print(f"ID учителя: {teacher_id}")
        print(f"Имя учителя: {teacher_name}")
        print(f"ID школы: {teacher_school_id}")
        print(f"Дата начала работы: {joining_date}")
        print(f"Специализация: {speciality}")
        print(f"Зарплата: {salary}")
        print(f"Опыт работы: {experience} лет")

    con.close()
    print("\nБаза test.db создана.")


def task2():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 2. Pandas и готовая база Students.db")

    if not STUDENTS_DB.exists():
        raise FileNotFoundError(
            "Положите файл Students.db рядом с этим Python-файлом."
        )

    working_db = BASE_DIR / "students_work.db"
    shutil.copy2(STUDENTS_DB, working_db)
    con = sqlite3.connect(working_db)
    students = pd.read_sql_query("SELECT * FROM Students", con)
    print("\nИсходная таблица Students:")
    print(students.to_string(index=False))

    new_students = pd.DataFrame({
        "Student_id": [205, 206, 207],
        "Student_name": ["Алексей", "Дмитрий", "Екатерина"],
        "School_id": [1, 2, 3]
    })
    new_students.to_sql("Students", con, if_exists="append", index=False)

    cars = pd.DataFrame({
        "Car": ["Toyota", "BMW", "Kia"],
        "Student_Id": [205, 206, 207]
    })
    cars.to_sql("Cars", con, if_exists="replace", index=False)

    result = pd.read_sql_query("""
        SELECT Students.Student_name, Cars.Car
        FROM Students
        JOIN Cars ON Students.Student_id = Cars.Student_Id
        ORDER BY Students.Student_id
    """, con)

    print("\nСтуденты и их автомобили:")
    print(result.to_string(index=False))
    result.to_excel(BASE_DIR / "task2.xlsx", index=False)
    print("\nФайл task2.xlsx сохранён. Рабочая копия базы: students_work.db")
    con.close()


def task3():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 3. Подключение через SQLAlchemy")

    engine = create_engine(f"sqlite:///{BASE_DIR / 'lab.db'}")
    employees = pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "name": ["Иван", "Мария", "Петр", "Анна", "Олег"],
        "department": ["IT", "Бухгалтерия", "IT", "Продажи", "Продажи"],
        "salary": [80000, 60000, 90000, 55000, 70000],
        "hire_date": ["2021-03-10", "2020-06-15", "2019-09-01",
                      "2022-01-20", "2018-11-05"]
    })

    employees.to_sql("employees", engine, if_exists="replace", index=False)
    with engine.connect() as conn:
        df_table = pd.read_sql_table("employees", conn)
        df_query = pd.read_sql_query(
            text("SELECT * FROM employees ORDER BY id"), conn
        )

    print("\nЧтение через read_sql_table:")
    print(df_table.to_string(index=False))
    print("\nЧтение через read_sql_query:")
    print(df_query.to_string(index=False))
    engine.dispose()


def task4():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 4. Параметризованные запросы и фильтрация")

    engine = create_engine(f"sqlite:///{BASE_DIR / 'lab.db'}")
    threshold = 70000

    with engine.connect() as conn:
        start = time.perf_counter()
        all_data = pd.read_sql_query(
            text("SELECT * FROM employees"), conn
        )
        filtered_pandas = all_data[all_data["salary"] >= threshold]
        pandas_time = time.perf_counter() - start
        pandas_memory = all_data.memory_usage(deep=True).sum()

        start = time.perf_counter()
        filtered_sql = pd.read_sql_query(
            text("SELECT * FROM employees WHERE salary >= :limit"),
            conn,
            params={"limit": threshold}
        )
        sql_time = time.perf_counter() - start
        sql_memory = filtered_sql.memory_usage(deep=True).sum()

    print(f"Фильтр: зарплата от {threshold}")
    print("\nФильтрация в pandas:")
    print(filtered_pandas.to_string(index=False))
    print(f"Время: {pandas_time:.6f} сек.")
    print(f"Память DataFrame: {pandas_memory} байт")
    print("\nФильтрация в SQL:")
    print(filtered_sql.to_string(index=False))
    print(f"Время: {sql_time:.6f} сек.")
    print(f"Память результата DataFrame: {sql_memory} байт")
    engine.dispose()


def task5():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 5. Чтение большой таблицы частями")

    engine = create_engine(f"sqlite:///{BASE_DIR / 'lab.db'}")
    row_count = 2_000_000

    with engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE IF EXISTS events")
        conn.exec_driver_sql("""
            CREATE TABLE events (
                id INTEGER PRIMARY KEY,
                category INTEGER NOT NULL,
                amount REAL NOT NULL
            )
        """)
        # Заполняем таблицу порциями, чтобы не создавать огромный DataFrame.
        for start_id in range(0, row_count, 100_000):
            batch = [
                (i, i % 5, float((i % 1000) + 1))
                for i in range(start_id, min(start_id + 100_000, row_count))
            ]
            conn.exec_driver_sql(
                "INSERT INTO events (id, category, amount) VALUES (?, ?, ?)",
                batch
            )

    with engine.connect() as conn:
        start = time.perf_counter()
        full_df = pd.read_sql_query("SELECT * FROM events", conn)
        full_time = time.perf_counter() - start
        full_memory = full_df.memory_usage(deep=True).sum()
        print(f"Прочитано строк целиком: {len(full_df)}")
        print(f"Время полного чтения: {full_time:.3f} сек.")
        print(f"Память DataFrame: {full_memory / 1024 / 1024:.2f} МБ")

        start = time.perf_counter()
        totals = {}
        for chunk in pd.read_sql_query(
            "SELECT category, amount FROM events", conn, chunksize=100_000
        ):
            part = chunk.groupby("category")["amount"].sum()
            for category, value in part.items():
                totals[category] = totals.get(category, 0) + value
        chunk_time = time.perf_counter() - start

        sql_result = pd.read_sql_query("""
            SELECT category, SUM(amount) AS total
            FROM events GROUP BY category ORDER BY category
        """, conn)

    chunk_result = pd.DataFrame(
        sorted(totals.items()), columns=["category", "total"]
    )
    print("\nАгрегация по частям:")
    print(chunk_result.to_string(index=False))
    print(f"Время чтения по частям: {chunk_time:.3f} сек.")
    print("\nАгрегация средствами SQL:")
    print(sql_result.to_string(index=False))
    print("\nРезультаты совпадают:",
          chunk_result["total"].round(6).equals(sql_result["total"].round(6)))
    del full_df
    engine.dispose()


def task6():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 6. Сравнение способов записи")

    engine = create_engine(f"sqlite:///{BASE_DIR / 'lab.db'}")
    df = pd.DataFrame({
        "id": range(1, 200_001),
        "value": [i * 1.5 for i in range(1, 200_001)],
        "category": [f"Группа {i % 10}" for i in range(1, 200_001)]
    })

    results = []
    for method_name, method, chunksize in [
        ("По умолчанию", None, None),
        ("method='multi'", "multi", 5000)
    ]:
        table = "write_default" if method is None else "write_multi"
        start = time.perf_counter()
        df.to_sql(table, engine, if_exists="replace", index=False,
                  method=method, chunksize=chunksize)
        results.append((method_name, time.perf_counter() - start))

    # Нативная пакетная запись SQLite через executemany.
    con = sqlite3.connect(BASE_DIR / "lab.db")
    cur = con.cursor()
    cur.execute("DROP TABLE IF EXISTS write_executemany")
    cur.execute("""
        CREATE TABLE write_executemany (
            id INTEGER, value REAL, category TEXT
        )
    """)
    start = time.perf_counter()
    cur.executemany(
        "INSERT INTO write_executemany VALUES (?, ?, ?)",
        df.itertuples(index=False, name=None)
    )
    con.commit()
    results.append(("sqlite3 executemany", time.perf_counter() - start))
    con.close()

    print("\nВремя записи 200 000 строк:")
    for name, elapsed in results:
        print(f"{name}: {elapsed:.3f} сек.")

    for mode in ["append", "replace"]:
        start = time.perf_counter()
        df.to_sql("write_compare", engine, if_exists=mode, index=False,
                  method="multi", chunksize=5000)
        print(f"if_exists='{mode}': {time.perf_counter() - start:.3f} сек.")

    engine.dispose()


def task7():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 7. Схема и индекс")

    con = sqlite3.connect(BASE_DIR / "lab.db")
    cur = con.cursor()
    cur.executescript("""
        DROP TABLE IF EXISTS indexed_employees;
        CREATE TABLE indexed_employees (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            salary REAL NOT NULL
        );
    """)
    cur.executemany(
        "INSERT INTO indexed_employees VALUES (?, ?, ?, ?)",
        [
            (i, f"Сотрудник {i}", f"Отдел {i % 20}", 30000 + (i % 100) * 1000)
            for i in range(1, 100_001)
        ]
    )
    con.commit()

    query = "SELECT * FROM indexed_employees WHERE department = ?"
    start = time.perf_counter()
    cur.execute(query, ("Отдел 5",)).fetchall()
    without_index = time.perf_counter() - start

    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_department "
        "ON indexed_employees(department)"
    )
    con.commit()

    start = time.perf_counter()
    cur.execute(query, ("Отдел 5",)).fetchall()
    with_index = time.perf_counter() - start

    print(f"SELECT без индекса: {without_index:.6f} сек.")
    print(f"SELECT с индексом: {with_index:.6f} сек.")
    print("\nСоответствие типов pandas и SQLite:")
    print("int64 -> INTEGER")
    print("float64 -> REAL")
    print("bool -> INTEGER (0/1)")
    print("object (str) -> TEXT")
    print("datetime64[ns] -> TEXT (ISO)")
    print("category -> TEXT")
    con.close()


def task8():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 8. DuckDB и Parquet")

    try:
        import duckdb
    except ImportError:
        print("DuckDB не установлен. Выполните: pip install duckdb")
        return

    engine = create_engine(f"sqlite:///{BASE_DIR / 'lab.db'}")
    with engine.connect() as conn:
        df = pd.read_sql_query(
            "SELECT id, category, amount FROM events", conn
        )

    parquet_path = BASE_DIR / "events.parquet"
    df.to_parquet(parquet_path, index=False)

    start = time.perf_counter()
    duck_result = duckdb.query(f"""
        SELECT category, SUM(amount) AS total
        FROM read_parquet('{parquet_path.as_posix()}')
        GROUP BY category ORDER BY category
    """).to_df()
    duck_time = time.perf_counter() - start

    start = time.perf_counter()
    sqlite_result = pd.read_sql_query("""
        SELECT category, SUM(amount) AS total
        FROM events GROUP BY category ORDER BY category
    """, engine)
    sqlite_time = time.perf_counter() - start

    print("\nРезультат DuckDB по Parquet:")
    print(duck_result.to_string(index=False))
    print(f"Время DuckDB: {duck_time:.3f} сек.")
    print(f"Время SQLite -> pandas: {sqlite_time:.3f} сек.")
    print("\nРезультаты совпадают:",
          duck_result["total"].round(6).equals(
              sqlite_result["total"].round(6)
          ))
    engine.dispose()


def task9():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 9. Простой ETL-пайплайн")

    engine = create_engine(f"sqlite:///{BASE_DIR / 'lab.db'}")
    with engine.connect() as conn:
        data = pd.read_sql_query("""
            SELECT id, name, department, salary, hire_date
            FROM employees
            WHERE salary >= :minimum
        """, conn, params={"minimum": 60000})

    # Transform: добавляем категорию зарплаты и стаж работы.
    data["salary_category"] = data["salary"].apply(
        lambda value: "Высокая" if value >= 80000
        else ("Средняя" if value >= 60000 else "Низкая")
    )
    data["hire_date"] = pd.to_datetime(data["hire_date"])
    data["work_years"] = (
        pd.Timestamp.today().normalize() - data["hire_date"]
    ).dt.days // 365

    # Load: сохраняем обработанные данные в новую таблицу.
    data.to_sql("employees_etl", engine, if_exists="replace", index=False)

    print("\nОбработанные данные:")
    print(data.to_string(index=False))
    summary = data.groupby("department").agg(
        employee_count=("id", "count"),
        average_salary=("salary", "mean")
    ).reset_index()
    print("\nИтоговая агрегация по отделам:")
    print(summary.to_string(index=False))
    engine.dispose()


def main():
    print("Лабораторная работа: Pandas и базы данных")
    print("Результаты и базы данных будут сохранены рядом с файлом.")

    task1()
    task2()
    task3()
    task4()
    task5()
    task6()
    task7()
    task8()
    task9()

    print("\n" + "=" * 60)
    print("Все задания выполнены.")
    print("Созданы файлы: test.db, students_work.db, lab.db, task2.xlsx, events.parquet")


if __name__ == "__main__":
    main()
