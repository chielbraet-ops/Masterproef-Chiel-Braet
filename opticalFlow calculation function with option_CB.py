
import cv2
import numpy as np
x=5

def opticalFlow_Calculation(video_path,save_path_with_filename_included, full_save=False):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0 
    counter=1
    frame_skip_constant=cap.get(cv2.CAP_PROP_FPS)
    actie_lijst=[]
    
    #first frame to use as old_frame in the first calculation
    cap.set(1,0)
    ret, first_frame = cap.read()
    old_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    if full_save== False :
        while True:
            #new_frame
            cap.set(1, int(round(counter * frame_skip_constant)))
            ret, new_frame = cap.read() #neemt vanzelf volgende frame en ret is den boolean
            if ret== False:
                print("geen frame",frame_count) 
                break
            else:
                new_gray = cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY)
            
                flow = cv2.calcOpticalFlowFarneback(old_gray, new_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                actie_lijst.append(np.mean(mag))
            
                #making old_frame from new_frame for next calculation
                old_gray= new_gray.copy()
                frame_count += 1  # Verhoog frame-teller
                counter+=1 #so that counter=2 in second calculation
                print(frame_count)
            
        cap.release()
        actie_data=np.array(actie_lijst)
        np.savetxt(save_path_with_filename_included,actie_data)  
        print(np.shape(actie_data))
        return actie_data   

    else:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        full= np.zeros((3600, height, width), dtype=np.float16)
        counter = 0
        counter_numpy=0
        while True:
            #new_frame
            cap.set(1, int(round(counter * frame_skip_constant)))
            ret, new_frame = cap.read() #neemt vanzelf volgende frame en ret is den boolean
            if ret== False:
                print("no frame",frame_count) 
                break
            else:
                new_gray = cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY)
            
                flow = cv2.calcOpticalFlowFarneback(old_gray, new_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                
                full[counter_numpy] =mag
                counter_numpy +=1 
                #making old_frame from new_frame for next calculation
                old_gray= new_gray.copy()
                frame_count += 1  # Verhoog frame-teller
                counter+=1 #so that counter=1 in second calculation
                print(frame_count)
                     
        cap.release()
        np.save('C:/Users/chiel/Thesis/full.npy', full)
        return full

opticalFlow_Calculation("C:/1AThesis/Video data/D68VOGH22.20240617_090000.mp4","C:/1AThesis/Code & gedoe/Actie plotting/tester.txt", True)
a=np.load('full.npy')
print(a)

####################################################################################################################################################"
