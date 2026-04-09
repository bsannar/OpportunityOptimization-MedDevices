from data_utilities.data_source_factory import create_device_data_source


def main() -> None:
    data_source = create_device_data_source()
    datapoints = data_source.get_datapoints_by_id(1)
    print(datapoints)


if __name__ == "__main__":
    main()