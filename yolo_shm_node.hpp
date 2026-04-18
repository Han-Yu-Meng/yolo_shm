/*******************************************************************************
 * Copyright (c) 2025.
 * YOLO Shm + ZMQ Node
 ******************************************************************************/

#include <iostream>
#include <string>
#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <zmq.hpp>
#include <opencv2/opencv.hpp>
#include <fins/node.hpp>

class YOLOShmNode : public fins::Node {
public:
    void define() override {
        set_name("YOLOShmNode");
        set_description("YOLO detection via Shared Memory and ZMQ.");
        set_category("Vision>AI");

        register_input<cv::Mat>("image", &YOLOShmNode::on_image);
        register_output<cv::Mat>("image");
    }

    void initialize() override {
        try {
            context_ = std::make_unique<zmq::context_t>(1);
            socket_ = std::make_unique<zmq::socket_t>(*context_, zmq::socket_type::req);
            socket_->connect("tcp://localhost:5555");
            logger->info("YOLOShmNode: ZMQ connected to tcp://localhost:5555");
        } catch (const zmq::error_t& e) {
            logger->error("YOLOShmNode: ZMQ Init Failed: {}", e.what());
        }

        shm_name_ = "fins_image_shm";
        shm_size_ = 640 * 640 * 3;

        shm_fd_ = shm_open(shm_name_.c_str(), O_CREAT | O_RDWR, 0666);
        if (shm_fd_ == -1) {
            logger->error("YOLOShmNode: shm_open failed");
            return;
        }

        if (ftruncate(shm_fd_, shm_size_) == -1) {
            logger->error("YOLOShmNode: ftruncate failed");
            return;
        }

        shm_ptr_ = mmap(0, shm_size_, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
        if (shm_ptr_ == MAP_FAILED) {
            logger->error("YOLOShmNode: mmap failed");
            shm_ptr_ = nullptr;
        }
    }

    ~YOLOShmNode() {
        if (shm_ptr_) munmap(shm_ptr_, shm_size_);
        if (shm_fd_ != -1) close(shm_fd_);
    }

    void run() override {}
    void pause() override {}
    void reset() override {}

    void on_image(const cv::Mat &input_img, fins::AcqTime acq_time) {
        logger->debug("YOLOShmNode: Received image frame {}x{}", input_img.cols, input_img.rows);
        if (input_img.empty() || !shm_ptr_ || !socket_) {
            logger->warn("YOLOShmNode: Input empty or resources not ready (shm: {}, socket: {})", 
                        (void*)shm_ptr_, (void*)socket_.get());
            send("image", input_img, acq_time);
            return;
        }

        int orig_cols = input_img.cols;
        int orig_rows = input_img.rows;

        cv::Mat resized;
        cv::resize(input_img, resized, cv::Size(640, 640));
        if (resized.type() != CV_8UC3) {
            cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
        }
        
        std::memcpy(shm_ptr_, resized.data, shm_size_);
        logger->debug("YOLOShmNode: Copied image to SHM, sending READY to ZMQ");

        try {
            zmq::message_t request("READY", 5);
            socket_->send(request, zmq::send_flags::none);

            logger->debug("YOLOShmNode: Waiting for DONE reply...");
            zmq::message_t reply;
            auto res = socket_->recv(reply, zmq::recv_flags::none);
            
            if (res && std::string(static_cast<char*>(reply.data()), reply.size()) == "DONE") {
                logger->debug("YOLOShmNode: Received DONE, reading back result");

                cv::Mat processed_img(640, 640, CV_8UC3);
                std::memcpy(processed_img.data, shm_ptr_, shm_size_);

                cv::Mat result_img;
                cv::resize(processed_img, result_img, cv::Size(orig_cols, orig_rows));
                send("image", result_img, acq_time);
            } else {
                logger->error("YOLOShmNode: Unexpected ZMQ reply or timeout");
                send("image", input_img, acq_time);
            }
        } catch (const zmq::error_t& e) {
            logger->error("YOLOShmNode: ZMQ error: {}", e.what());
            send("image", input_img, acq_time);
        }
    }

private:
    std::string shm_name_;
    size_t shm_size_;
    int shm_fd_ = -1;
    void* shm_ptr_ = nullptr;

    std::unique_ptr<zmq::context_t> context_;
    std::unique_ptr<zmq::socket_t> socket_;
};

EXPORT_NODE(YOLOShmNode)
