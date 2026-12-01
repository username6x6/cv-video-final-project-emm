"""Часть 2: сравните признаки внешности и подключите DeepSORT.

Реализуйте три функции. Загрузка данных, метрики и видео уже готовы.
После базового запуска исследуйте ошибки и проверьте своё улучшение.
"""
import numpy as np
import math
from players.people_metrics import iou

from players.people_metrics import iou
from deep_sort_realtime.deepsort_tracker import DeepSort
from deep_sort_realtime.deep_sort.detection import Detection

def cosine_distances(queries, gallery):
    """Вычисление матрицы косинусных расстояний."""
    """Вычислить косинусные расстояния между запросами и образцами.
    
        Аргументы:
            queries (np.ndarray): признаки запросов [Q, D].
            gallery (np.ndarray): признаки известных образцов [G, D].
    
        Возвращает:
            np.ndarray: расстояния [Q, G] от 0 до 2; меньше — больше сходство.
    
        Нормализуйте векторы, не меняя входные массивы. Нулевой вектор,
        NaN/Inf или неверная размерность должны вызывать ValueError.
        Пустые Q и G допустимы: сохраните форму результата [Q, G].
        """
    queries = np.asarray(queries, dtype=np.float64)
    gallery = np.asarray(gallery, dtype=np.float64)

    # Проверка размерностей.
    if queries.ndim != 2 or gallery.ndim != 2:
        raise ValueError("Expected two-dimensional arrays")

    if queries.shape[1] != gallery.shape[1]:
        raise ValueError("Embedding dimensions must match")

    # Проверка NaN и Inf.
    if not np.all(np.isfinite(queries)):
        raise ValueError("Invalid query embeddings")

    if not np.all(np.isfinite(gallery)):
        raise ValueError("Invalid gallery embeddings")

    # Вычисление длин векторов.
    query_norms = np.linalg.norm(
        queries, axis=1, keepdims=True
    )

    gallery_norms = np.linalg.norm(
        gallery, axis=1, keepdims=True
    )

    # Нулевой вектор нельзя нормализовать.
    if np.any(query_norms == 0):
        raise ValueError("Zero query embedding")

    if np.any(gallery_norms == 0):
        raise ValueError("Zero gallery embedding")

    # Нормализация без изменения входных массивов.
    q = queries / query_norms
    g = gallery / gallery_norms

    # Косинусное сходство всех пар.
    similarity = q @ g.T

    # Преобразование сходства в расстояние.
    distances = 1.0 - similarity

    return np.clip(distances, 0.0, 2.0)



def identify_people(
    queries,
    gallery,
    gallery_ids,
    threshold=0.3
):

    """Найти ближайший известный образец или ответить «неизвестно».
    
        Аргументы:
            queries (np.ndarray): признаки запросов [Q, D].
            gallery (np.ndarray): признаки образцов [G, D].
            gallery_ids (np.ndarray): целочисленные ID образцов [G].
            threshold (float): наибольшее допустимое расстояние.
    
        Возвращает:
            np.ndarray: целочисленные ID [Q]. Если ближайшее расстояние больше
                threshold или gallery пуста, верните -1 для этого запроса.
    
        Используйте cosine_distances. При равных расстояниях выбирайте
        первый образец. Правильные ID запросов этой функции неизвестны.
        """
    distances = cosine_distances(
        queries, gallery
    )

    gallery_ids = np.asarray(
        gallery_ids, dtype=int
    )

    q_count, g_count = distances.shape

    if gallery_ids.shape != (g_count,):
        raise ValueError("Invalid gallery IDs")

    # По умолчанию все игроки неизвестны.
    result = np.full(
        q_count, -1, dtype=int
    )

    if g_count == 0:
        return result

    # Индекс ближайшего образца для каждого запроса.
    nearest = np.argmin(
        distances, axis=1
    )

    minimum = distances[
        np.arange(q_count), nearest
    ]

    # Принимаем только достаточно близкие образцы.
    accepted = minimum <= threshold

    result[accepted] = gallery_ids[
        nearest[accepted]
    ]

    return result




def track_with_deepsort(
    data,
    fps,
    max_age_s=1.0,
    cosine_threshold=0.3
):

    """Сопроводить людей по готовым детекциям и признакам внешности.
    
        Аргументы:
            data (dict): frames — все шаги; det_frame — кадр каждой детекции;
                bbox [N, 4] — рамки xyxy; confidence [N] — уверенность;
                embeddings [N, 512] — признаки внешности.
            fps (float): частота исходного видео, до прореживания кадров.
            max_age_s (float): время ожидания трека без наблюдений, в секундах.
            cosine_threshold (float): порог сопоставления по внешности.
    
        Возвращает:
            list[dict]: по одному элементу {frame, time_s, tracks} на шаг.
                Формат каждого трека с примером приведён в docs/API.md.
    
        Используйте библиотеку deep-sort-realtime с внешними признаками.
        Выполняйте predict/update и на пустых шагах. Шаг кадров получите
        из frames (для единственного кадра примите 2). Время ожидания
        в шагах: ceil(max_age_s * fps / шаг). Разметка в data не передаётся.
        """
    frames = np.asarray(data["frames"])
    det_frames = np.asarray(data["det_frame"])
    boxes = np.asarray(data["bbox"], dtype=float)
    confidences = np.asarray(data["confidence"])
    embeddings = np.asarray(data["embeddings"])

    if len(frames) == 0:
        return []

    # Шаг исходных кадров в кеше.
    stride = (
        int(frames[1] - frames[0])
        if len(frames) > 1
        else 2
    )

    # Перевод времени жизни трека в шаги.
    max_age = math.ceil(
        max_age_s * fps / stride
    )

    # Создаём трекер без встроенной модели внешности.
    tracker = DeepSort(
        max_age=max_age,
        n_init=3,
        max_iou_distance=0.7,
        max_cosine_distance=cosine_threshold,
        nn_budget=50,
        embedder=None
    )

    rows = []

    for frame in frames:

        frame = int(frame)

        indices = np.flatnonzero(
            det_frames == frame
        )

        detections = []

        # Преобразуем входные детекции.
        for idx in indices:

            idx = int(idx)

            x1, y1, x2, y2 = boxes[idx]

            # DeepSORT ожидает формат LTWH.
            ltwh = np.array([
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ], dtype=float)

            detection = Detection(
                ltwh,
                float(confidences[idx]),
                embeddings[idx].copy(),
                class_name="person",
                others=idx
            )

            detections.append(detection)

        # Прогноз выполняется на каждом шаге.
        tracker.tracker.predict()

        # Обновление выполняется даже на пустом кадре.
        tracker.tracker.update(detections)

        frame_tracks = []

        for tr in tracker.tracker.tracks:

            if tr.is_deleted():
                continue

            missed_steps = int(
                tr.time_since_update
            )

            observed = missed_steps == 0

            detection_index = None

            if observed:

                detection_index = int(
                    tr.get_det_supplementary()
                )

                # Для наблюдаемого трека используем
                # исходную рамку принятой детекции.
                bbox = boxes[
                    detection_index
                ].copy()

            else:

                # Для ненаблюдаемого — прогноз Калмана.
                bbox = np.asarray(
                    tr.to_ltrb(),
                    dtype=float
                )

            # Проверка корректности рамки.
            valid = (
                bbox.shape == (4,)
                and np.all(np.isfinite(bbox))
                and bbox[2] > bbox[0]
                and bbox[3] > bbox[1]
            )

            bbox = (
                bbox.tolist()
                if valid
                else None
            )

            frame_tracks.append({
                "track_id": str(tr.track_id),
                "bbox": bbox,
                "confirmed": bool(
                    tr.is_confirmed()
                ),
                "observed": bool(observed),
                "missed_steps": missed_steps,
                "detection_index": detection_index
            })

        rows.append({
            "frame": frame,
            "time_s": float(frame / fps),
            "tracks": frame_tracks
        })

    return rows


def track_with_iou(
    data,
    fps,
    max_age_s=0.5,
    iou_threshold=0.3
):
    """Реализовать простой трекер без признаков внешности и фильтра Калмана.
    
        Аргументы:
            data (dict): тот же формат детекций, что у track_with_deepsort.
            fps (float): частота исходного видео.
            max_age_s (float): срок хранения трека после последней детекции.
            iou_threshold (float): минимальное IoU для допустимого сопоставления.
    
        Возвращает:
            list[dict]: тот же формат кадров и треков, что у DeepSORT.
    
        Сопоставляйте последние рамки и текущие детекции один-к-одному по IoU.
        Можно использовать жадный выбор или scipy.linear_sum_assignment.
        Несопоставленная детекция создаёт новый ID. Просроченный трек удаляется
        до сопоставления; номера не переиспользуются. Пока трек ждёт наблюдения,
        сохраняйте последнюю рамку и observed=False. Все треки confirmed=True
        с создания. Признаки embeddings не используйте. IoU можно взять из
        players/people_metrics.py. Обработайте также пустые шаги и пустое видео.
        """
    frames = np.asarray(data["frames"])
    det_frames = np.asarray(data["det_frame"])
    boxes = np.asarray(data["bbox"], dtype=float)

    active = {}
    next_id = 1
    rows = []

    for step, frame in enumerate(frames):

        frame = int(frame)
        time_s = frame / fps

        # Индексы детекций текущего кадра.
        indices = np.flatnonzero(
            det_frames == frame
        )

        # Удаляем просроченные треки.
        expired = [
            tid for tid, tr in active.items()
            if time_s - tr["last_time"] > max_age_s
        ]

        for tid in expired:
            del active[tid]

        # В начале шага наблюдения ещё не назначены.
        for tr in active.values():
            tr["observed"] = False
            tr["detection_index"] = None

        track_ids = list(active)

        matched_tracks = set()
        matched_detections = set()

        # Сопоставляем старые рамки с новыми.
        if track_ids and len(indices):

            previous_boxes = [
                active[tid]["bbox"]
                for tid in track_ids
            ]

            overlaps = iou(
                previous_boxes,
                boxes[indices]
            )

            pairs = []

            for a in range(len(track_ids)):
                for b in range(len(indices)):

                    value = float(overlaps[a, b])

                    if value >= iou_threshold:
                        pairs.append((value, a, b))

            # Сначала рассматриваем максимальные IoU.
            pairs.sort(
                key=lambda p: p[0],
                reverse=True
            )

            for value, a, b in pairs:

                tid = track_ids[a]
                det_idx = int(indices[b])

                if tid in matched_tracks:
                    continue

                if det_idx in matched_detections:
                    continue

                active[tid].update({
                    "bbox": boxes[det_idx].copy(),
                    "last_time": time_s,
                    "last_step": step,
                    "observed": True,
                    "detection_index": det_idx
                })

                matched_tracks.add(tid)
                matched_detections.add(det_idx)

        # Создаём ID для новых детекций.
        for idx in indices:

            idx = int(idx)

            if idx in matched_detections:
                continue

            active[next_id] = {
                "bbox": boxes[idx].copy(),
                "last_time": time_s,
                "last_step": step,
                "observed": True,
                "detection_index": idx
            }

            next_id += 1

        # Формируем результат текущего кадра.
        frame_tracks = []

        for tid, tr in active.items():

            frame_tracks.append({
                "track_id": str(tid),
                "bbox": tr["bbox"].tolist(),
                "confirmed": True,
                "observed": tr["observed"],
                "missed_steps": step - tr["last_step"],
                "detection_index": tr["detection_index"]
            })

        rows.append({
            "frame": frame,
            "time_s": float(time_s),
            "tracks": frame_tracks
        })

    return rows



def player_statistics(rows, fps, image_size, grid_size=(12, 8)):

    """Рассчитать движение и карту посещений отдельно для каждого ID.
    
        Аргументы:
            rows (list[dict]): полная последовательность выходов трекера.
            fps (float): частота обработанных шагов (частота кеша, не исходника).
            image_size (tuple): ширина и высота исходного кадра в пикселях.
            grid_size (tuple): число столбцов и строк тепловой карты.
    
        Возвращает:
            dict: ключ — строковый ID; значение — словарь с observed_frames,
                observed_time_s, distance_px, mean_speed_px_s, max_speed_px_s
                и heatmap — список строк счётчиков посещений [строки, столбцы].
    
        Учитывайте только confirmed=True, observed=True и bbox не None.
        Положение — середина нижней стороны bbox. Время наблюдения равно
        observed_frames / fps. Путь и скорости считайте только между соседними
        шагами с наблюдением того же ID: через пропуски не соединяйте.
        Средняя скорость = суммарный путь / время этих соседних интервалов;
        без интервалов скорость 0. Для карты ограничьте точку границами кадра.
        Это статистика в плоскости изображения, не физические метры на площадке.
        """
    width, height = image_size
    cols, grid_rows = grid_size

    stats = {}
    previous = {}

    for step, row in enumerate(rows):

        current = {}
        time_s = float(row["time_s"])

        for tr in row["tracks"]:

            # Учитываем только подтверждённые наблюдения.
            if not tr["confirmed"]:
                continue

            if not tr["observed"]:
                continue

            if tr["bbox"] is None:
                continue

            tid = str(tr["track_id"])

            x1, y1, x2, y2 = tr["bbox"]

            # Середина нижней стороны прямоугольника.
            x = (x1 + x2) / 2
            y = y2

            position = np.array([x, y], dtype=float)

            # Создаём статистику нового ID.
            if tid not in stats:

                stats[tid] = {
                    "observed_frames": 0,
                    "distance_px": 0.0,
                    "interval_time_s": 0.0,
                    "max_speed_px_s": 0.0,
                    "heatmap": np.zeros(
                        (grid_rows, cols),
                        dtype=int
                    )
                }

            item = stats[tid]

            item["observed_frames"] += 1

            # Путь только между соседними наблюдениями.
            if tid in previous:

                old_position, old_time = previous[tid]

                dt = time_s - old_time

                if dt > 0:

                    distance = float(
                        np.linalg.norm(
                            position - old_position
                        )
                    )

                    speed = distance / dt

                    item["distance_px"] += distance
                    item["interval_time_s"] += dt

                    item["max_speed_px_s"] = max(
                        item["max_speed_px_s"],
                        speed
                    )

            # Ограничиваем координаты границами кадра
            # при построении тепловой карты.
            clipped_x = np.clip(x, 0, width - 1)
            clipped_y = np.clip(y, 0, height - 1)

            col = int(clipped_x / width * cols)
            grid_row = int(
                clipped_y / height * grid_rows
            )

            item["heatmap"][grid_row, col] += 1

            # Запоминаем наблюдение текущего шага.
            current[tid] = (position, time_s)

        # Храним только предыдущий шаг.
        # Это исключает соединение через пропуски.
        previous = current

    # Формируем итоговый результат.
    for tid, item in stats.items():

        item["observed_time_s"] = (
            item["observed_frames"] / fps
        )

        interval_time = item.pop(
            "interval_time_s"
        )

        item["mean_speed_px_s"] = (
            item["distance_px"] / interval_time
            if interval_time > 0
            else 0.0
        )

        # Преобразуем NumPy-массив для записи в JSON.
        item["heatmap"] = item["heatmap"].tolist()

    return stats

