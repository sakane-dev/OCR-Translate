import os
import argparse
import logging

# DLL読み込み競合による「WinError 127」を回避するため、Paddleより先に環境にあればTorchを読み込む
try:
    import torch
except ImportError:
    pass

from paddleocr import PaddleOCR

# PaddleOCRの大量のデバッグログを非表示にする（警告以上のみ表示）
logging.getLogger('ppocr').setLevel(logging.WARNING)

def main():
    # PowerShell等、コマンドラインから引数を受け取れるように設定
    parser = argparse.ArgumentParser(description="指定フォルダ内のPNG画像をOCR（日本語）し、テキストを出力します。")
    parser.add_argument("-i", "--input", type=str, default=r"C:\scan", help="入力PNG画像フォルダのパス (例: C:\scan)")
    parser.add_argument("-o", "--output", type=str, default=r"C:\scan_text", help="出力先フォルダのパス (例: C:\scan_text)")
    args = parser.parse_args()

    input_dir = args.input
    output_dir = args.output

    if not os.path.exists(input_dir):
        print(f"エラー: 入力フォルダ '{input_dir}' が見つかりません。")
        print(f"PowerShell実行例: python .\\ocr_translate_batch.py -i \"C:\\MyScans\" -o \"C:\\OutputText\"")
        return

    print(f"入力フォルダ: {input_dir}")
    print(f"出力フォルダ: {output_dir}")
    print("OCRモデルをロード中...")

    # OCRエンジンの初期化 (日本語)
    # GPU(cuDNN)の環境依存エラーを暫定的に回避するため、CPUモード(use_gpu=False)で稼働させます
    ocr = PaddleOCR(use_angle_cls=True, lang='japan', use_gpu=False)

    os.makedirs(output_dir, exist_ok=True)
    merged_output_path = os.path.join(output_dir, "merged_output.txt")

    # 結合ファイルを開く
    with open(merged_output_path, "w", encoding="utf-8") as merged_file:
        # サブフォルダ含め、画像ファイルを一覧化してソートする
        image_files = []
        for root, _, files in os.walk(input_dir):
            for filename in files:
                if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                    image_files.append(os.path.join(root, filename))

        image_files.sort()

        if not image_files:
            print("入力フォルダ内に画像ファイル (.png, .jpg) が見つかりませんでした。")
            return

        for input_path in image_files:
            filename = os.path.basename(input_path)
            print(f"処理中: {filename} ... ", end="", flush=True)

            # OCR実行 (一部破損画像でエラー終了するのを防ぐ)
            try:
                result = ocr.ocr(input_path, cls=True)
            except Exception as e:
                print(f"画像読み込みエラー: {e}")
                continue

            # 結果が空（文字が検出されなかった）場合の安全対策
            if not result or not result[0]:
                text_combined = ""
                print("文字が検出されませんでした。")
            else:
                # 縦書き（右から左）に対応し、分離したテキストボックスを同じ列として結合する処理
                boxes = []
                for line_data in result[0]:
                    box_pts = line_data[0]
                    text = line_data[1][0]
                    xs = [pt[0] for pt in box_pts]
                    ys = [pt[1] for pt in box_pts]
                    cx = sum(xs) / 4.0
                    cy = sum(ys) / 4.0
                    w = max(xs) - min(xs)
                    h = max(ys) - min(ys)
                    boxes.append({"cx": cx, "cy": cy, "w": w, "h": h, "text": text})

                # X座標が大きい（右側）順にソート
                boxes.sort(key=lambda b: b["cx"], reverse=True)

                columns = []
                current_col = []

                for b in boxes:
                    if not current_col:
                        current_col.append(b)
                    else:
                        col_cx_avg = sum(cb["cx"] for cb in current_col) / len(current_col)
                        col_w_avg = sum(cb["w"] for cb in current_col) / len(current_col)

                        # X座標の差が文字幅の約70%以内なら、同じ「行（縦の一列）」と判定する
                        if abs(b["cx"] - col_cx_avg) < max(col_w_avg * 0.7, 15):
                            current_col.append(b)
                        else:
                            columns.append(current_col)
                            current_col = [b]

                if current_col:
                    columns.append(current_col)

                # 各行（列）の中で、上から下へ（Y座標の昇順）ソートして、改行なしでくっつける
                merged_lines = []
                for col in columns:
                    col.sort(key=lambda b: b["cy"])
                    line_text = "".join(cb["text"] for cb in col)
                    merged_lines.append(line_text)

                text_combined = "\n".join(merged_lines)
                print("完了")

            # ページ別の個別テキストファイル出力
            output_name = f"{os.path.splitext(filename)[0]}.txt"
            output_path = os.path.join(output_dir, output_name)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(text_combined + "\n")

            # 結合ファイル (merged_output.txt) への追記
            merged_file.write(f"\n===== {filename} =====\n")
            merged_file.write(text_combined + "\n")

    print(f"\n処理がすべて完了しました。")
    print(f"出力先フォルダ: {output_dir}")

if __name__ == "__main__":
    main()
