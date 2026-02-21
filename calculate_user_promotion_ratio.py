"""
유저판촉비율 계산 스크립트
Daily MTD Flash Report 기준

계산 지표:
1. 차감매출액대비 유저판촉비율 = 유저판촉비 / 차감매출액
2. 전체거래액대비 유저판촉비율 = 유저판촉비 / 전체거래액
"""


def calculate_user_promotion_ratios(
    net_sales: float,
    total_transaction: float,
    user_promotion_cost: float
) -> dict:
    """
    유저판촉비율 계산

    Args:
        net_sales: 차감매출액 (M)
        total_transaction: 전체거래액 (M)
        user_promotion_cost: 유저판촉비 (M)

    Returns:
        dict: 계산된 비율들
    """
    ratio_vs_net_sales = (user_promotion_cost / net_sales * 100) if net_sales else 0
    ratio_vs_total_transaction = (user_promotion_cost / total_transaction * 100) if total_transaction else 0

    return {
        "차감매출액대비_유저판촉비율": round(ratio_vs_net_sales, 2),
        "전체거래액대비_유저판촉비율": round(ratio_vs_total_transaction, 2),
    }


def main():
    # 월누적 요약 데이터 (단위: M)
    data = {
        "차감매출액": 1155,
        "전체거래액": 3432,
        "현장거래액": 49,
        "유저판촉비": 260,
        "병원판촉비": 149,
        "Blended_ROAS": 297,
        "공헌이익률": 65,
    }

    # 비율 계산
    ratios = calculate_user_promotion_ratios(
        net_sales=data["차감매출액"],
        total_transaction=data["전체거래액"],
        user_promotion_cost=data["유저판촉비"]
    )

    # 결과 출력
    print("=" * 50)
    print("유저판촉비율 계산 결과")
    print("=" * 50)
    print(f"\n입력 데이터:")
    print(f"  - 차감매출액: {data['차감매출액']}M")
    print(f"  - 전체거래액: {data['전체거래액']}M")
    print(f"  - 유저판촉비: {data['유저판촉비']}M")
    print(f"\n계산 결과:")
    print(f"  - 차감매출액대비 유저판촉비율: {ratios['차감매출액대비_유저판촉비율']}%")
    print(f"  - 전체거래액대비 유저판촉비율: {ratios['전체거래액대비_유저판촉비율']}%")
    print("=" * 50)

    return ratios


if __name__ == "__main__":
    main()
