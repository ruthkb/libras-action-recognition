// SPDX-License-Identifier: GPL-3.0-or-later
//
// Batch version of the 2015 `handtld.cpp` (Ruth Keglevich de Buzin, UFMG), steps 1-5 of the TCC pipeline:
// MOG2 background subtraction -> arm rectangles -> hand boxes -> motld (multi-object TLD) -> trajectory image.
//
// It links against `motld` (C. Lutz, T. Engesser, 2012, GPLv3), including the author's 2015 modification of
// MultiObjectTLD::getDebugImage (trajectory points only from boxes >= 140 px wide, objects with index > 2).
// Because of that, this file is GPL-3.0, unlike the rest of the repository (Apache-2.0). motld itself is not
// included here: see original_cpp/README.md.
//
// Changes from the 2015 file, all marked "BATCH:":
//   - reads a video file (argv[1]) instead of the webcam, and writes the trajectory image to argv[2];
//   - resizes every frame to 1280x720, the scale the 2015 constants were tuned for;
//   - no window, no waitKey, no output video;
//   - prints frames and time.
// Everything else (constants, order of operations, quirks) is kept as it was.

#include "highgui.h"
#include "opencv2/core.hpp"
#include <opencv2/core/utility.hpp>
#include "opencv2/imgproc.hpp"
#include "opencv2/video/background_segm.hpp"
#include "opencv2/videoio.hpp"
#include "opencv2/highgui.hpp"
#include "opencv2/imgcodecs.hpp"
#include <stdio.h>
#include <iostream>
#include <vector>

#include "motld/MultiObjectTLD.h"
#include "motld/Trajectory.h"

using namespace std;
using namespace cv;

IplImage* curImage = NULL;
int drawMode = 4;
bool learningEnabled = true;
int ivWidth, ivHeight;

void FromRGB(Matrix& maRed, Matrix& maGreen, Matrix& maBlue);
double Amount(Mat dst);

int main(int argc, const char** argv){
    if (argc < 3) {
        fprintf(stderr, "usage: handtld_batch <video> <trajectory.png>\n");
        return 2;
    }
    VideoCapture cap;
    cap.open(argv[1]);                                   // BATCH: file instead of cap.open(0)
    if( !cap.isOpened() ) {
        printf("can not open video file %s\n", argv[1]);
        return 1;
    }

    ivWidth  = 1280;                                     // BATCH: fixed processing size
    ivHeight = 720;
    int size = ivWidth*ivHeight;

    Matrix maRed;
    Matrix maGreen;
    Matrix maBlue;
    vector<unsigned char> img_tld_buf(size*3);           // BATCH: heap instead of a 2.7 MB stack array
    unsigned char* img_tld = img_tld_buf.data();

    Ptr<BackgroundSubtractor> bg_model = createBackgroundSubtractorMOG2(500, 16, false);

    Mat img0, img, fgmask, fgimg, imgout, raw;

    int x=0,y=0,w=0,h=0;
    int backgroundFrame=50;

    MOTLDSettings settings(COLOR_MODE_RGB);
    settings.useColor = false;
    MultiObjectTLD p(ivWidth, ivHeight, settings);
    CvSize wsize = {ivWidth, ivHeight};
    curImage = cvCreateImage(wsize, IPL_DEPTH_8U, 3);

    Trajectory trajectory;
    trajectory.init(200);

    int nframes = 0;
    int64 t0 = getTickCount();
    for(;;){
        vector<vector<Point> > contours;
        cap >> raw;
        if( raw.empty() ) break;
        resize(raw, img0, Size(ivWidth, ivHeight), 0, 0, INTER_AREA);   // BATCH
        nframes++;

        img0.copyTo(img);

        if( imgout.empty() ) {
            imgout.create(img.size(), img.type());
            imgout = Scalar::all(0);
        }

        if(backgroundFrame>0) {
            bg_model->apply(img, fgmask, -1);
            backgroundFrame--;
        }else {
            bg_model->apply(img, fgmask, 0);
        }

        if( fgimg.empty() ) fgimg.create(img.size(), img.type());
        fgimg  = Scalar::all(0);
        img.copyTo(fgimg, fgmask);

        IplImage frameIpl = fgimg;
        IplImage* frame = &frameIpl;
        for(int j = 0; j<size; j++){
          img_tld[j] = frame->imageData[j*3+2];
          img_tld[j+size] = frame->imageData[j*3+1];
          img_tld[j+2*size] = frame->imageData[j*3];
        }
        p.processFrame(img_tld);

        cvtColor(fgimg, fgimg, COLOR_BGR2GRAY);
        erode(fgimg,fgimg,Mat());
        dilate(fgimg,fgimg,Mat());
        findContours(fgimg, contours, RETR_TREE, CHAIN_APPROX_SIMPLE);

        for(size_t i=0;i<contours.size();i++){
            if(contourArea(contours[i])>=5000){
                vector<vector<Point> > tcontours;
                tcontours.push_back(contours[i]);
                vector<vector<int> > hullsI(1);
                convexHull(Mat(tcontours[0]),hullsI[0],false);
                RotatedRect rect=minAreaRect(Mat(tcontours[0]));
                if(hullsI[0].size()>0)  {
                    Point2f rect_points[4]; rect.points( rect_points );
                    int m_point=0;
                    double dist1 =  sqrt (pow(fabs(rect_points[0].x - rect_points[1].x), 2) +
                                          pow(fabs(rect_points[0].y - rect_points[1].y), 2) );
                    double dist3 =  sqrt (pow(fabs(rect_points[0].x - rect_points[3].x), 2) +
                                          pow(fabs(rect_points[0].y - rect_points[3].y), 2) );
                    if (dist1 > dist3){
                        m_point = 1;
                    }else{
                        m_point = 3;
                    }
                    Rect brect = rect.boundingRect();
                    if (brect.x > 0 && brect.width > 0    &&
                        brect.x+brect.width < img0.cols   &&
                        brect.y+brect.height < img0.rows  &&
                        brect.y > 0 && brect.height > 0 ){
                        Mat roi( fgimg, brect);
                        double tot = Amount(roi);
                        x = brect.x;
                        y = brect.y;
                        if (x > 1 && tot > 140000) {
                            if (m_point == 1){
                                w = 200;
                                h = 200;
                                if (p.getStatus(0) == STATUS_LOST){
                                    ObjectBox b = {(float)x,(float)y,(float)w,(float)h,0};
                                    p.addObject(b);
                                }
                            }else{
                                x = x + w*0.63;
                                w = 200;
                                h = 200;
                                if (p.getStatus(0) == STATUS_LOST){
                                    ObjectBox b = {(float)x,(float)y,(float)w,(float)h,0};
                                    p.addObject(b);
                                }
                            }
                        }
                    }
                }
            }
        }

        p.getDebugImage(trajectory, img_tld, maRed, maGreen, maBlue, drawMode);
        p.enableLearning(learningEnabled);
    }

    // BATCH: the trajectory alone, white on black, like the 2015 images in Drive data/train/*.jpg
    IplImage* traj = cvCreateImage(wsize, IPL_DEPTH_8U, 3);
    cvZero(traj);
    trajectory.drawTrajectory(traj);
    Mat trajMat = cvarrToMat(traj), grey;
    cvtColor(trajMat, grey, COLOR_BGR2GRAY);
    threshold(grey, grey, 0, 255, THRESH_BINARY);
    imwrite(argv[2], grey);

    double secs = (getTickCount() - t0) / getTickFrequency();
    printf("%s frames=%d seconds=%.2f ms_per_frame=%.1f\n", argv[1], nframes, secs, 1000.0 * secs / max(nframes, 1));
    cvReleaseImage(&traj);
    cvReleaseImage(&curImage);
    return 0;
}

void FromRGB(Matrix& maRed, Matrix& maGreen, Matrix& maBlue){
  for(int i = 0; i < ivWidth*ivHeight; ++i){
    curImage->imageData[3*i+2] = maRed.data()[i];
    curImage->imageData[3*i+1] = maGreen.data()[i];
    curImage->imageData[3*i+0] = maBlue.data()[i];
  }
}

// Kept as in 2015, including reading a 1-channel image through Vec3b.
double Amount(Mat dst){
    double result = 0;
    for (int i = 0; i < dst.cols ; i++){
        for (int j = 0; j < dst.rows; j++) {
            Vec3b bw = dst.at<Vec3b>(Point(i,j));
            result += (int)bw.val[0];
        }
    }
    return result;
}
