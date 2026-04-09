from data_utilities.data_config import include_only
from data_utilities.data_source_factory import create_device_data_source


def main() -> None:

    data_source = create_device_data_source()
    include_only("product_name")
    datapoints = data_source.get_datapoints_by_id(1)


    product_name = datapoints
    print(product_name)




if __name__ == "__main__":
    main()